"""Evaluate VQA image retrieval with transparent query enrichment modes.

The answer-enriched modes use gold answers and are therefore oracle/upper-bound
analyses, not runtime retrieval claims.
"""
from __future__ import annotations

import json
import sys
import time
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
REPORT_PATH = config.REPORTS_DIR / "vqa_query_enrichment_eval.json"
VQA_DATASETS = {"vqa_rad", "pathvqa"}
GENERIC_QUERIES = {
    "what is present?",
    "what does this image show?",
    "where is this?",
    "what is seen?",
    "what can be seen?",
}


def enriched_query(case: dict) -> str:
    query = str(case.get("query") or "").strip()
    answer = str(case.get("gold_answer") or "").strip()
    if answer:
        return f"{query} Answer/finding: {answer}"
    return query


def is_generic_query(query: str) -> bool:
    return query.lower().strip() in GENERIC_QUERIES


def evaluate_mode(retriever: ImageRetriever, cases: list[dict], aliases: dict[str, str], mode: str) -> dict:
    rows = []
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    improved_examples = []
    for i, case in enumerate(cases):
        dataset = case.get("dataset") or case.get("dataset_hint") or "unknown"
        gold_id = normalize_gold_image_id(case, aliases)
        if not gold_id:
            continue

        use_answer = "answer" in mode
        use_dataset = "dataset_aware" in mode
        query = enriched_query(case) if use_answer else str(case.get("query") or "")
        result = retriever.search_by_text(
            query,
            top_k=config.RETRIEVAL_TOP_K_FINAL,
            dataset_hint=dataset if use_dataset else None,
            expand_k=100 if use_dataset else None,
        )
        retrieved = candidate_ids(result.candidates)
        row = {
            "case_index": i,
            "dataset": dataset,
            "query": case.get("query"),
            "gold_answer": case.get("gold_answer"),
            "eval_query": query,
            "gold_image_id": gold_id,
            "retrieved_ids": retrieved,
            "top1": retrieved[0] if retrieved else None,
            "hit@5": gold_id in retrieved[:5],
            "recall@5": recall_at_k(retrieved, [gold_id], 5),
            "precision@5": precision_at_k(retrieved, [gold_id], 5),
            "mrr": mrr(retrieved, [gold_id]),
            "is_generic_query": is_generic_query(str(case.get("query") or "")),
        }
        rows.append(row)
        by_dataset[dataset].append(row)
    return {
        "mode": mode,
        "overall": metric_summary(rows, 5),
        "by_dataset": {dataset: metric_summary(ds_rows, 5) for dataset, ds_rows in sorted(by_dataset.items())},
        "generic_query_count": sum(1 for r in rows if r["is_generic_query"]),
        "per_case": rows,
        "improved_examples": improved_examples,
    }


def mode_delta(base: dict, other: dict) -> dict:
    return {
        "overall_recall@5_delta": other["overall"].get("recall@5", 0.0) - base["overall"].get("recall@5", 0.0),
        "by_dataset_recall@5_delta": {
            ds: other["by_dataset"].get(ds, {}).get("recall@5", 0.0) - base["by_dataset"].get(ds, {}).get("recall@5", 0.0)
            for ds in sorted(set(base.get("by_dataset", {})) | set(other.get("by_dataset", {})))
        },
    }


def add_improved_examples(base: dict, mode: dict) -> None:
    base_rows = {r["case_index"]: r for r in base["per_case"]}
    examples = []
    for row in mode["per_case"]:
        base_row = base_rows.get(row["case_index"])
        if base_row and not base_row["hit@5"] and row["hit@5"]:
            examples.append({
                "case_index": row["case_index"],
                "dataset": row["dataset"],
                "query": row["query"],
                "gold_answer": row["gold_answer"],
                "baseline_top1": base_row["top1"],
                "enriched_top1": row["top1"],
                "gold_image_id": row["gold_image_id"],
            })
        if len(examples) >= 10:
            break
    mode["improved_examples"] = examples


def main() -> None:
    config.ensure_dirs()
    eval_path = EVAL_PATH if EVAL_PATH.exists() else config.EVAL_CASES_FINAL
    meta_path = config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl"
    aliases = build_image_id_aliases(meta_path)
    all_cases = load_cases(eval_path)
    cases = [
        c for c in all_cases
        if c.get("modality") == "image"
        and (c.get("dataset") or c.get("dataset_hint")) in VQA_DATASETS
        and normalize_gold_image_id(c, aliases)
    ]

    retriever = ImageRetriever(use_faiss=True)
    start = time.time()
    modes = {}
    for mode in [
        "question_only",
        "question_dataset_aware",
        "question_answer_enriched_oracle",
        "question_answer_dataset_aware_oracle",
    ]:
        modes[mode] = evaluate_mode(retriever, cases, aliases, mode)

    base = modes["question_only"]
    for mode_name, mode_report in modes.items():
        if mode_name != "question_only":
            mode_report["delta_vs_question_only"] = mode_delta(base, mode_report)
            add_improved_examples(base, mode_report)

    report = {
        "suite": "vqa_query_enrichment_eval",
        "eval_path": str(eval_path),
        "case_count": len(cases),
        "datasets": sorted(VQA_DATASETS),
        "top_k": config.RETRIEVAL_TOP_K_FINAL,
        "elapsed_seconds": round(time.time() - start, 2),
        "claim_boundary": {
            "answer_enriched_modes": "Oracle/upper-bound only: they use gold_answer and are not runtime retrieval claims.",
            "purpose": "Diagnose whether missing answer/finding terms explain low VQA exact image-ID recall.",
            "not_claimed": [
                "runtime answer-aware retrieval",
                "clinical visual reasoning",
                "lesion-level localization",
            ],
        },
        "modes": modes,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    printable = {
        "suite": report["suite"],
        "case_count": report["case_count"],
        "modes": {
            name: {
                "overall": mode["overall"],
                "by_dataset": mode["by_dataset"],
                "delta_vs_question_only": mode.get("delta_vs_question_only"),
            }
            for name, mode in modes.items()
        },
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
