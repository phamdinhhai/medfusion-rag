"""
scripts/build_pathvqa_eval_cases.py — Build supplemental PathVQA eval cases.

PROJECT_GUIDE notes eval_cases_final.json has no PathVQA coverage. This script
samples PathVQA records and creates a supplemental eval file for multimodal
retrieval/answering evaluation.

Output:
  eval_data/pathvqa_eval_cases.json
  eval_data/eval_cases_with_pathvqa.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_cases(records: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)

    # Prefer validation/test if available; fall back to train.
    split_priority = ["validation", "test", "train", "main"]
    selected_pool = []
    for split in split_priority:
        selected_pool = [r for r in records if r.get("split") == split]
        if selected_pool:
            break

    if not selected_pool:
        selected_pool = records

    sample_n = min(n, len(selected_pool))
    sampled = rng.sample(selected_pool, sample_n)

    cases = []
    for r in sampled:
        record_id = r.get("record_id", "")
        split = r.get("split", "train")
        question = (r.get("question") or r.get("text") or "").strip()
        answer = (r.get("answer") or "").strip()

        cases.append({
            "query": question,
            "gold_image_id": f"pathvqa-image-pathvqa-{record_id}",
            "gold_text_id": f"pathvqa-text-pathvqa-{record_id}",
            "gold_answer": answer,
            "query_language": "en",
            "modality": "image",
            "dataset_hint": "pathvqa",
            "dataset": "pathvqa",
            "task_type": "qa_image_pathology",
            "split": split,
        })

    return cases


def main():
    parser = argparse.ArgumentParser(description="Build supplemental PathVQA eval cases")
    parser.add_argument("--n", type=int, default=50, help="Number of PathVQA cases")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    processed_path = config.DATASET_PROCESSED["pathvqa"]
    if not processed_path.exists():
        raise FileNotFoundError(processed_path)

    records = load_jsonl(processed_path)
    cases = build_cases(records, n=args.n, seed=args.seed)

    config.EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.EVAL_DATA_DIR / "pathvqa_eval_cases.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    merged_path = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        base_cases = json.load(f)
    merged = base_cases + cases
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"Created {len(cases)} PathVQA eval cases")
    print(f"  PathVQA only: {out_path}")
    print(f"  Merged eval : {merged_path}")


if __name__ == "__main__":
    main()
