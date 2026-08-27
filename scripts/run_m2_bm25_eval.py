"""
scripts/run_m2_bm25_eval.py — BM25 Baseline Retrieval Evaluation.

Evaluates BM25-only retrieval on eval_cases_final.json to get
immediate baseline numbers while dense embedding runs separately.

Handles gold_text_id format mismatch:
  gold: 'medqa-text-medqa-test-0'   -> corpus: 'medqa:test:test-0'
  gold: 'bioasq-text-bioasq-train-984' -> corpus: 'bioasq:train:train-984'

Output:
  reports/m2_bm25_baseline.json
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from tqdm import tqdm

import config
from config import ensure_dirs
from src.eval.retrieval_eval import recall_at_k, precision_at_k, mrr

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"
BM25_META_PATH   = INDEX_DIR / "bm25_meta.jsonl"

# Known dataset names for gold_text_id parsing
DATASET_NAMES = ["mimic_cxr", "vqa_rad", "medqa", "bioasq", "pathvqa", "roco"]
# Sorted longest-first to match 'mimic_cxr' before 'mi' etc.
DATASET_NAMES.sort(key=len, reverse=True)


# Known split name remapping (eval data vs actual processed data)
# mimic_cxr eval uses 'train' but processed data uses 'main'
SPLIT_REMAP = {
    "mimic_cxr": {"train": "main", "test": "main", "validation": "main"},
}


def gold_id_to_corpus_id(gold_text_id: str) -> str:
    """
    Convert eval case gold_text_id to corpus parent_global_id.
    
    Input:  'medqa-text-medqa-test-0'
    Output: 'medqa:test:test-0'
    
    Input:  'mimic_cxr-text-mimic_cxr-train-0'
    Output: 'mimic_cxr:main:main-0'  (remapped split + record_id)
    
    Pattern: '{dataset}-text-{dataset}-{split}-{n}'
    """
    for ds in DATASET_NAMES:
        prefix = f"{ds}-text-{ds}-"
        if gold_text_id.startswith(prefix):
            remainder = gold_text_id[len(prefix):]   # e.g. 'test-0', 'train-5839'
            # Parse split and number
            for split_name in ["validation", "train", "test", "main"]:
                if remainder.startswith(split_name + "-"):
                    num = remainder[len(split_name) + 1:]  # e.g. '0', '5839'
                    
                    # Remap split if needed (e.g., mimic_cxr train -> main)
                    actual_split = SPLIT_REMAP.get(ds, {}).get(split_name, split_name)
                    actual_record_id = f"{actual_split}-{num}"
                    
                    return f"{ds}:{actual_split}:{actual_record_id}"
            # fallback: use the whole remainder
            return f"{ds}:unknown:{remainder}"
    
    # If no match, return as-is
    return gold_text_id


def load_bm25_resources():
    """Load BM25 model and metadata."""
    logger.info("Loading BM25 index and metadata ...")
    
    # Load metadata
    meta: list[dict] = []
    with open(BM25_META_PATH, encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    
    # Load BM25 model
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)
    
    logger.info(f"  BM25: {len(meta)} documents loaded")
    return bm25, meta


def load_eval_cases():
    """Load all eval cases (text + image) and convert gold IDs."""
    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        all_cases = json.load(f)
    
    # Keep cases with gold_text_id
    valid_cases = []
    for c in all_cases:
        gold = c.get("gold_text_id", "")
        if not gold:
            continue
        c["_corpus_gold_id"] = gold_id_to_corpus_id(gold)
        valid_cases.append(c)
    
    logger.info(f"Eval cases: {len(all_cases)} total, {len(valid_cases)} with gold_text_id")
    
    # Show distribution
    from collections import Counter
    ds_dist = Counter(c.get("dataset", "?") for c in valid_cases)
    logger.info(f"  By dataset: {dict(ds_dist)}")
    
    return valid_cases


def eval_bm25(bm25, meta: list[dict], cases: list[dict], top_k: int = 5) -> dict:
    """Evaluate BM25 retrieval."""
    results_by_dataset: dict[str, list[dict]] = {}
    all_r5, all_p5, all_mrr = [], [], []
    
    for case in tqdm(cases, desc="BM25 eval"):
        query = case["query"]
        gold_corpus_id = case["_corpus_gold_id"]
        ds = case.get("dataset", "unknown")
        
        # BM25 search
        scores = bm25.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        retrieved_ids = [meta[i].get("parent_global_id", "") for i in top_idx]
        gold_ids = [gold_corpus_id]
        
        r5 = recall_at_k(retrieved_ids, gold_ids, top_k)
        p5 = precision_at_k(retrieved_ids, gold_ids, top_k)
        m = mrr(retrieved_ids, gold_ids)
        
        all_r5.append(r5)
        all_p5.append(p5)
        all_mrr.append(m)
        
        if ds not in results_by_dataset:
            results_by_dataset[ds] = {"r5": [], "p5": [], "mrr": []}
        results_by_dataset[ds]["r5"].append(r5)
        results_by_dataset[ds]["p5"].append(p5)
        results_by_dataset[ds]["mrr"].append(m)
    
    # Aggregate
    overall = {
        "recall_at_5": round(float(np.mean(all_r5)), 4) if all_r5 else 0,
        "precision_at_5": round(float(np.mean(all_p5)), 4) if all_p5 else 0,
        "mrr": round(float(np.mean(all_mrr)), 4) if all_mrr else 0,
        "count": len(cases),
    }
    
    per_dataset = {}
    for ds, vals in results_by_dataset.items():
        per_dataset[ds] = {
            "recall_at_5": round(float(np.mean(vals["r5"])), 4),
            "precision_at_5": round(float(np.mean(vals["p5"])), 4),
            "mrr": round(float(np.mean(vals["mrr"])), 4),
            "count": len(vals["r5"]),
        }
    
    return {"overall": overall, "per_dataset": per_dataset}


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "m2_bm25_eval.log", mode="w", encoding="utf-8"),
        ],
    )
    ensure_dirs()
    start = time.time()

    logger.info("=" * 60)
    logger.info("M2 BM25 Baseline Retrieval Evaluation")
    logger.info("=" * 60)

    # Load resources
    bm25, meta = load_bm25_resources()
    cases = load_eval_cases()

    if not cases:
        logger.warning("No eval cases with gold_text_id. Exiting.")
        sys.exit(0)

    # Verify ID mapping on first case
    sample = cases[0]
    logger.info(f"  Sample gold_text_id  : {sample.get('gold_text_id')}")
    logger.info(f"  -> corpus gold id    : {sample.get('_corpus_gold_id')}")

    # Run evaluation
    logger.info("\n--- Running BM25 retrieval evaluation ---")
    results = eval_bm25(bm25, meta, cases, top_k=5)

    # Print results
    logger.info("\n--- Results ---")
    o = results["overall"]
    logger.info(f"Overall ({o['count']} cases):")
    logger.info(f"  Recall@5    : {o['recall_at_5']}")
    logger.info(f"  Precision@5 : {o['precision_at_5']}")
    logger.info(f"  MRR         : {o['mrr']}")
    
    for ds, r in sorted(results["per_dataset"].items()):
        logger.info(f"\n  {ds} ({r['count']} cases):")
        logger.info(f"    Recall@5 = {r['recall_at_5']}, P@5 = {r['precision_at_5']}, MRR = {r['mrr']}")

    # Save report
    elapsed = time.time() - start
    report = {
        "pipeline": "M2_bm25_baseline_eval",
        "elapsed_seconds": round(elapsed, 1),
        "method": "bm25_only",
        "total_eval_cases": len(cases),
        "results": results,
    }
    report_path = config.REPORTS_DIR / "m2_bm25_baseline.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"\nReport saved: {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
