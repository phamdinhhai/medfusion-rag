"""MIMIC-CXR report-linked/finding-level analysis.

The current image index does not expose a stable study/report ID or linked_text_id
for MIMIC-CXR. This evaluator therefore reports an honest report-similarity proxy
using the indexed findings/impression text available in image metadata.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from scripts.run_m2_image_retrieval_eval import (
    build_image_id_aliases,
    candidate_ids,
    load_cases,
    metric_summary,
    normalize_gold_image_id,
)
from src.eval.retrieval_eval import mrr, precision_at_k, recall_at_k
from src.retrieval.image_retriever import ImageRetriever

EVAL_PATH = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
REPORT_PATH = config.REPORTS_DIR / "mimic_report_linked_eval.json"
STOPWORDS = set(
    "the a an and or of in on with to is are was were be been there no without for by as at from this that".split()
)
FINDINGS = {
    "pneumothorax": {"pneumothorax"},
    "pleural_effusion": {"effusion", "pleural"},
    "cardiomegaly": {"cardiomegaly", "cardiac", "heart", "enlarged"},
    "edema": {"edema", "vascular", "congestion"},
    "consolidation": {"consolidation", "opacity", "opacities", "pneumonia"},
    "atelectasis": {"atelectasis", "basilar"},
    "low_lung_volume": {"low", "volume", "volumes"},
    "nodule_mass": {"nodule", "nodules", "mass", "metastases"},
    "tube_line": {"tube", "catheter", "line", "picc", "endotracheal", "enteric"},
}


def load_image_meta(path: Path) -> dict[str, dict]:
    meta = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            gid = row.get("global_id")
            if gid:
                meta[gid] = row
    return meta


def report_text(row: dict | None) -> str:
    if not row:
        return ""
    sections = ((row.get("metadata") or {}).get("sections") or {})
    return " ".join(
        str(x or "")
        for x in [sections.get("findings"), sections.get("impression"), row.get("caption_or_qa_text")]
    )


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", text.lower()) if len(t) >= 3 and t not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def finding_labels(text: str) -> set[str]:
    toks = tokens(text)
    labels = set()
    for label, terms in FINDINGS.items():
        if toks & terms:
            labels.add(label)
    return labels


def main() -> None:
    config.ensure_dirs()
    eval_path = EVAL_PATH if EVAL_PATH.exists() else config.EVAL_CASES_FINAL
    meta_path = config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl"
    aliases = build_image_id_aliases(meta_path)
    meta = load_image_meta(meta_path)
    all_cases = load_cases(eval_path)
    cases = [
        c for c in all_cases
        if c.get("modality") == "image"
        and (c.get("dataset") or c.get("dataset_hint")) == "mimic_cxr"
        and normalize_gold_image_id(c, aliases)
    ]

    retriever = ImageRetriever(use_faiss=True)
    rows = []
    for i, case in enumerate(cases):
        query = str(case.get("query") or "")
        gold_id = normalize_gold_image_id(case, aliases)
        result = retriever.search_by_text(
            query,
            top_k=config.RETRIEVAL_TOP_K_FINAL,
            dataset_hint="mimic_cxr",
            expand_k=100,
        )
        retrieved = candidate_ids(result.candidates)
        gold_text = report_text(meta.get(gold_id))
        gold_tokens = tokens(gold_text)
        gold_findings = finding_labels(gold_text)
        similarities = []
        finding_overlaps = []
        for rid in retrieved[:5]:
            cand_text = report_text(meta.get(rid))
            cand_tokens = tokens(cand_text)
            cand_findings = finding_labels(cand_text)
            similarities.append(jaccard(gold_tokens, cand_tokens))
            finding_overlaps.append(bool(gold_findings and (gold_findings & cand_findings)))
        max_similarity = max(similarities) if similarities else 0.0
        row = {
            "case_index": i,
            "query": query,
            "gold_image_id": gold_id,
            "retrieved_ids": retrieved,
            "top1": retrieved[0] if retrieved else None,
            "hit@5": gold_id in retrieved[:5],
            "recall@5": recall_at_k(retrieved, [gold_id], 5),
            "precision@5": precision_at_k(retrieved, [gold_id], 5),
            "mrr": mrr(retrieved, [gold_id]),
            "gold_findings": sorted(gold_findings),
            "max_report_jaccard@5": max_similarity,
            "report_similarity_hit@5": max_similarity >= 0.18,
            "finding_overlap_hit@5": any(finding_overlaps),
        }
        rows.append(row)

    report_similarity_rate = sum(r["report_similarity_hit@5"] for r in rows) / len(rows) if rows else 0.0
    finding_overlap_rate = sum(r["finding_overlap_hit@5"] for r in rows) / len(rows) if rows else 0.0
    report = {
        "suite": "mimic_report_linked_eval",
        "eval_path": str(eval_path),
        "case_count": len(rows),
        "metadata_capability": {
            "has_linked_text_id": any((m.get("linked_text_id") for m in meta.values() if m.get("dataset") == "mimic_cxr")),
            "has_sections": any((((m.get("metadata") or {}).get("sections") or {}).get("has_sections")) for m in meta.values() if m.get("dataset") == "mimic_cxr"),
            "study_level_available": False,
            "note": "MIMIC image metadata contains report findings/impression sections but no stable linked_text_id/study ID in the indexed manifest.",
        },
        "claim_boundary": {
            "metric_type": "report-similarity/finding-overlap proxy for MIMIC-CXR",
            "not_claimed": [
                "exact study-level retrieval",
                "clinical report linkage validation",
                "lesion-level localization",
            ],
        },
        "exact_image_id": metric_summary(rows, 5),
        "report_similarity_hit@5_threshold": 0.18,
        "report_similarity_hit@5": report_similarity_rate,
        "finding_overlap_hit@5": finding_overlap_rate,
        "per_case": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "suite": report["suite"],
        "case_count": report["case_count"],
        "exact_image_id": report["exact_image_id"],
        "report_similarity_hit@5": report["report_similarity_hit@5"],
        "finding_overlap_hit@5": report["finding_overlap_hit@5"],
        "metadata_capability": report["metadata_capability"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
