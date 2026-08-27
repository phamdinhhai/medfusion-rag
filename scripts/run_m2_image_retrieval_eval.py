"""
scripts/run_m2_image_retrieval_eval.py — Evaluate local image FAISS retrieval.

Evaluates text-to-image retrieval over image-labeled eval cases from:
  - eval_data/eval_cases_with_pathvqa.json when available
  - otherwise data/eval_cases_final.json

Output:
  reports/m2_image_retrieval_eval.json
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.retrieval.image_retriever import ImageRetriever
from src.eval.retrieval_eval import recall_at_k, precision_at_k, mrr

logger = logging.getLogger(__name__)

EVAL_PATH = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
REPORT_PATH = config.REPORTS_DIR / "m2_image_retrieval_eval.json"


LEGACY_IMAGE_ID_RE = re.compile(r"^(?P<dataset>[^-]+)-image-(?P=dataset)-(?P<split>[^-]+)-(?P<num>\d+)$")


def load_cases(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_image_id_aliases(meta_path: Path) -> dict[str, str]:
    """Build aliases from legacy eval gold_image_id strings to indexed global_id."""
    aliases: dict[str, str] = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            gid = row.get("global_id")
            dataset = row.get("dataset")
            split = row.get("split")
            image_path = row.get("image_path") or ""
            if not gid or not dataset:
                continue

            aliases[gid] = gid
            stem = Path(image_path).stem
            record_id = gid.split(":")[-1]

            # Current eval legacy patterns.
            aliases[f"{dataset}-image-{dataset}-{record_id}"] = gid
            aliases[f"{dataset}-image-{dataset}-{split}-{record_id}"] = gid
            aliases[f"{dataset}-image-{stem}"] = gid

            # VQA-RAD old pattern: vqa_rad-image-vqa_rad-train-0 -> vqa_rad:train:train-0
            if dataset == "vqa_rad" and record_id.startswith(f"{split}-"):
                num = record_id.rsplit("-", 1)[-1]
                aliases[f"{dataset}-image-{dataset}-{split}-{num}"] = gid

            # MIMIC eval was created from train-like numbering but indexed as main-N.
            if dataset == "mimic_cxr" and record_id.startswith("main-"):
                num = record_id.rsplit("-", 1)[-1]
                aliases[f"{dataset}-image-{dataset}-train-{num}"] = gid
                aliases[f"{dataset}-image-{dataset}-main-{num}"] = gid

            # PathVQA pattern: pathvqa-image-pathvqa-pathvqa-validation-228.
            if dataset == "pathvqa":
                aliases[f"{dataset}-image-{dataset}-{record_id}"] = gid

            # ROCO pattern uses the original filename stem.
            if dataset == "roco" and stem:
                aliases[f"{dataset}-image-{stem}"] = gid
    return aliases


def normalize_gold_image_id(case: dict, aliases: dict[str, str]) -> str | None:
    """Map eval gold image IDs to image index global_id format."""
    raw = case.get("gold_image_id") or case.get("gold_id") or case.get("image_id")
    if not raw:
        return None
    if raw in aliases:
        return aliases[raw]
    if ":" in raw:
        return raw

    match = LEGACY_IMAGE_ID_RE.match(raw)
    if match:
        dataset = match.group("dataset")
        split = match.group("split")
        num = int(match.group("num"))
        return f"{dataset}:{split}:{split}-{num}"

    return raw


def candidate_ids(candidates) -> list[str]:
    return [c.global_id for c in candidates]


def metric_summary(rows: list[dict], k: int = 5) -> dict:
    if not rows:
        return {"count": 0, f"recall@{k}": 0.0, f"precision@{k}": 0.0, "mrr": 0.0}
    return {
        "count": len(rows),
        f"recall@{k}": sum(r[f"recall@{k}"] for r in rows) / len(rows),
        f"precision@{k}": sum(r[f"precision@{k}"] for r in rows) / len(rows),
        "mrr": sum(r["mrr"] for r in rows) / len(rows),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    config.ensure_dirs()

    eval_path = EVAL_PATH if EVAL_PATH.exists() else config.EVAL_CASES_FINAL
    meta_path = config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl"
    aliases = build_image_id_aliases(meta_path)
    all_cases = load_cases(eval_path)
    image_cases = [c for c in all_cases if c.get("modality") == "image" and normalize_gold_image_id(c, aliases)]

    logger.info("Eval path: %s", eval_path)
    logger.info("Image cases: %s", len(image_cases))

    retriever = ImageRetriever(use_faiss=True)
    per_case = []
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    start = time.time()

    for i, case in enumerate(image_cases, 1):
        query = case["query"]
        gold_id = normalize_gold_image_id(case, aliases)
        result = retriever.search_by_text(query, top_k=config.RETRIEVAL_TOP_K_FINAL)
        retrieved = candidate_ids(result.candidates)
        row = {
            "case_index": i - 1,
            "dataset": case.get("dataset") or case.get("dataset_hint") or "unknown",
            "query": query,
            "gold_image_id_raw": case.get("gold_image_id"),
            "gold_image_id": gold_id,
            "retrieved_ids": retrieved,
            "top1": retrieved[0] if retrieved else None,
            "hit@5": gold_id in retrieved[:5],
            "recall@5": recall_at_k(retrieved, [gold_id], 5),
            "precision@5": precision_at_k(retrieved, [gold_id], 5),
            "mrr": mrr(retrieved, [gold_id]),
        }
        per_case.append(row)
        by_dataset[row["dataset"]].append(row)
        if i % 25 == 0:
            logger.info("Evaluated %s/%s image cases", i, len(image_cases))

    report = {
        "eval_path": str(eval_path),
        "index_path": str(config.PIPELINE_OUTPUT_DIR / "indexes" / "image_faiss.index"),
        "meta_path": str(meta_path),
        "gold_alias_count": len(aliases),
        "retriever": "BiomedCLIP image FAISS + lightweight text-to-image rerank",
        "top_k": config.RETRIEVAL_TOP_K_FINAL,
        "case_count": len(per_case),
        "overall": metric_summary(per_case, 5),
        "by_dataset": {dataset: metric_summary(rows, 5) for dataset, rows in sorted(by_dataset.items())},
        "metric_interpretation": {
            "exact_image_id_recall": (
                "Measures whether the exact gold image ID appears in top-k. This is appropriate "
                "for caption-image retrieval datasets such as ROCO, but is overly strict for "
                "VQA-style questions and report-linked chest X-ray workflows where multiple images "
                "or linked reports can provide clinically relevant evidence."
            ),
            "roco": "Caption-image matching is aligned with BiomedCLIP pretraining and exact image ID evaluation.",
            "pathvqa_vqa_rad": (
                "Many questions ask about visual attributes/findings rather than retrieving one canonical image. "
                "Exact ID miss does not necessarily mean the retrieved images are clinically unrelated."
            ),
            "mimic_cxr": (
                "MIMIC-CXR is better evaluated through report-linked or multi-hop image-to-text evidence, "
                "because answer grounding often depends on the radiology report associated with an image."
            ),
        },
        "known_limitations": [
            "No expert-verified lesion bounding boxes are available for lesion-level retrieval evaluation.",
            "Exact image-ID metrics understate usefulness for report-linked MIMIC-CXR queries.",
            "VQA-RAD/PathVQA require attribute/finding-level or answer-level evaluation beyond exact image ID.",
        ],
        "recommended_eval": [
            "Report-linked multi-hop evidence coverage for MIMIC-CXR.",
            "Finding/anatomy-level image retrieval evaluation.",
            "Expert-reviewed lesion-level visual grounding in future work.",
        ],
        "latency_total_ms": (time.time() - start) * 1000,
        "failures_top5_sample": [r for r in per_case if not r["hit@5"]][:25],
        "per_case": per_case,
    }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Report written: %s", REPORT_PATH)
    logger.info("Overall: %s", report["overall"])
    logger.info("By dataset: %s", report["by_dataset"])


if __name__ == "__main__":
    main()
