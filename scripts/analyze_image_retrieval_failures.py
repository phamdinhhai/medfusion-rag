"""Analyze root causes of image retrieval failures.

Reads the improved image retrieval report and classifies each case into a small
set of reproducible failure categories for defense documentation.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config

INPUT_PATH = config.REPORTS_DIR / "m2_image_retrieval_improved_eval.json"
REPORT_PATH = config.REPORTS_DIR / "image_retrieval_failure_analysis.json"

GENERIC_QUERIES = {
    "what is present?",
    "what does this image show?",
    "where is this?",
    "what is seen?",
    "what can be seen?",
}
STOPWORDS = set("what does this image show is are there present where in the of a an any on with to was were how did".split())

REMEDIATION = {
    "hit": "No remediation needed for this case.",
    "query_too_generic": "Use VQA-specific query rewriting/enrichment or answer-level evaluation.",
    "same_dataset_but_exact_id_miss": "Use hard-negative reranking, study/finding-level evaluation, report linkage, or VLM reranker.",
    "cross_dataset_drift": "Use dataset/source gating before retrieval and anatomy-specific filtering.",
    "mixed_dataset_drift": "Increase dataset-aware rerank strength and add source/anatomy gating.",
}


def content_tokens(query: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", query.lower()) if len(t) >= 3 and t not in STOPWORDS]


def classify(row: dict) -> str:
    if row.get("hit@5"):
        return "hit"
    dataset = row.get("dataset") or "unknown"
    query = (row.get("query") or "").lower().strip()
    retrieved = row.get("retrieved_ids") or []
    top_ds = [rid.split(":")[0] if ":" in rid else "unknown" for rid in retrieved[:5]]
    same_dataset = sum(1 for ds in top_ds if ds == dataset)
    if query in GENERIC_QUERIES or len(content_tokens(query)) <= 2:
        return "query_too_generic"
    if same_dataset == 5:
        return "same_dataset_but_exact_id_miss"
    if same_dataset == 0:
        return "cross_dataset_drift"
    return "mixed_dataset_drift"


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input report: {INPUT_PATH}")
    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    improved = data.get("improved", {})
    rows = improved.get("per_case", [])

    by_dataset: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    classified_rows = []
    for row in rows:
        cause = classify(row)
        dataset = row.get("dataset") or "unknown"
        by_dataset[dataset][cause] += 1
        compact = {
            "case_index": row.get("case_index"),
            "dataset": dataset,
            "query": row.get("query"),
            "gold_image_id": row.get("gold_image_id"),
            "top1": row.get("top1"),
            "retrieved_top5": (row.get("retrieved_ids") or [])[:5],
            "cause": cause,
            "remediation": REMEDIATION[cause],
        }
        classified_rows.append(compact)
        if len(examples[dataset][cause]) < 5:
            examples[dataset][cause].append(compact)

    summary = {
        dataset: {
            cause: count
            for cause, count in sorted(counter.items())
        }
        for dataset, counter in sorted(by_dataset.items())
    }
    total_counter = Counter()
    for counter in by_dataset.values():
        total_counter.update(counter)

    report = {
        "suite": "image_retrieval_failure_analysis",
        "source": str(INPUT_PATH),
        "case_count": len(rows),
        "cause_summary_overall": dict(sorted(total_counter.items())),
        "cause_summary_by_dataset": summary,
        "remediation_by_cause": REMEDIATION,
        "examples_by_dataset_and_cause": {
            ds: dict(causes) for ds, causes in sorted(examples.items())
        },
        "classified_cases": classified_rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "suite": report["suite"],
        "case_count": report["case_count"],
        "cause_summary_overall": report["cause_summary_overall"],
        "cause_summary_by_dataset": report["cause_summary_by_dataset"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
