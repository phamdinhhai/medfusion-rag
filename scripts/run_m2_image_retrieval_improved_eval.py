"""Compare baseline vs improved image retrieval settings.

The improved mode is dataset-aware and uses a larger candidate pool before
lightweight lexical/finding/anatomy reranking. It does not use gold IDs for
ranking; it only uses dataset source metadata that is available in eval cases.
"""
from __future__ import annotations

import json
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
from src.retrieval.image_retriever import ImageRetriever
from src.eval.retrieval_eval import recall_at_k, precision_at_k, mrr

REPORT_PATH = config.REPORTS_DIR / "m2_image_retrieval_improved_eval.json"


def evaluate_mode(retriever: ImageRetriever, image_cases: list[dict], aliases: dict[str, str], mode: str) -> dict:
    rows = []
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for i, case in enumerate(image_cases, 1):
        query = case["query"]
        dataset = case.get("dataset") or case.get("dataset_hint") or "unknown"
        gold_id = normalize_gold_image_id(case, aliases)
        if mode == "open_corpus_baseline":
            result = retriever.search_by_text(query, top_k=config.RETRIEVAL_TOP_K_FINAL)
        elif mode == "dataset_aware_rerank":
            result = retriever.search_by_text(
                query,
                top_k=config.RETRIEVAL_TOP_K_FINAL,
                dataset_hint=dataset,
                expand_k=100,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        retrieved = candidate_ids(result.candidates)
        row = {
            "case_index": i - 1,
            "dataset": dataset,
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
        rows.append(row)
        by_dataset[dataset].append(row)
    return {
        "mode": mode,
        "overall": metric_summary(rows, 5),
        "by_dataset": {dataset: metric_summary(ds_rows, 5) for dataset, ds_rows in sorted(by_dataset.items())},
        "failures_top5_sample": [r for r in rows if not r["hit@5"]][:20],
        "per_case": rows,
    }


def delta(new: dict, old: dict) -> dict:
    out = {
        "overall_recall@5_delta": new["overall"]["recall@5"] - old["overall"]["recall@5"],
        "by_dataset_recall@5_delta": {},
    }
    for dataset, row in new["by_dataset"].items():
        old_row = old["by_dataset"].get(dataset, {})
        out["by_dataset_recall@5_delta"][dataset] = row.get("recall@5", 0.0) - old_row.get("recall@5", 0.0)
    return out


def main() -> None:
    config.ensure_dirs()
    eval_path = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
    if not eval_path.exists():
        eval_path = config.EVAL_CASES_FINAL
    meta_path = config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl"
    aliases = build_image_id_aliases(meta_path)
    all_cases = load_cases(eval_path)
    image_cases = [c for c in all_cases if c.get("modality") == "image" and normalize_gold_image_id(c, aliases)]

    retriever = ImageRetriever(use_faiss=True)
    baseline = evaluate_mode(retriever, image_cases, aliases, "open_corpus_baseline")
    improved = evaluate_mode(retriever, image_cases, aliases, "dataset_aware_rerank")
    report = {
        "suite": "m2_image_retrieval_improved_eval",
        "eval_path": str(eval_path),
        "case_count": len(image_cases),
        "top_k": config.RETRIEVAL_TOP_K_FINAL,
        "important_note": (
            "dataset_aware_rerank uses dataset source metadata and a larger candidate pool. "
            "It should be reported as an improved/source-aware setting, not silently mixed with open-corpus baseline."
        ),
        "baseline": baseline,
        "improved": improved,
        "delta": delta(improved, baseline),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("suite", "case_count", "top_k", "important_note", "delta")}, ensure_ascii=False, indent=2))
    print("baseline overall", baseline["overall"])
    print("improved overall", improved["overall"])
    print("improved by_dataset", improved["by_dataset"])


if __name__ == "__main__":
    main()
