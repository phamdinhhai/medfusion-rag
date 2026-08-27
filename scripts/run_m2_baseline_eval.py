"""
scripts/run_m2_baseline_eval.py — M2a Baseline Retrieval Evaluation.

Measures Recall@5, Precision@5, MRR on eval_cases_final.json.
Runs dense (FAISS) retrieval, sparse (BM25) retrieval, and hybrid (RRF).

This satisfies the mandatory baseline from PROJECT_GUIDE section 6.5:
  - Text dense-only Recall@5 > 0.5
  - Text hybrid vs dense-only comparison

Output:
  reports/m2_baseline.json

Usage:
  python scripts/run_m2_baseline_eval.py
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

import config
from config import ensure_dirs
from src.indexing.text_embedder import TextEmbedder
from src.indexing.faiss_index import FaissTextIndex
from src.eval.retrieval_eval import recall_at_k, precision_at_k, mrr
from src.eval.id_mapping import candidate_global_id, gold_id_to_corpus_id

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH  = INDEX_DIR / "text_meta.jsonl"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"


def setup_logging():
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "m2_baseline_eval.log", mode="w", encoding="utf-8"),
        ],
    )


def rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def load_eval_cases() -> list[dict]:
    """Load eval cases, filtering to text-only for this baseline."""
    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        cases = json.load(f)

    text_cases = [
        c for c in cases
        if c.get("modality", "") in ("text", "text_only", "")
        and c.get("gold_text_id")
    ]
    logger.info(f"Loaded {len(cases)} eval cases, {len(text_cases)} text cases with gold_text_id")
    return text_cases


def eval_dense(
    embedder: TextEmbedder,
    faiss_idx: FaissTextIndex,
    cases: list[dict],
    top_k: int = 5,
) -> dict:
    """Evaluate dense-only retrieval."""
    r5, p5, mrr_vals = [], [], []
    
    for case in cases:
        query = case["query"]
        gold_id = gold_id_to_corpus_id(case["gold_text_id"])
        gold_ids = [gold_id]

        qvec = embedder.encode_one(query)
        results = faiss_idx.search(qvec, top_k=top_k)
        retrieved = [candidate_global_id(r[0]) for r in results]

        r5.append(recall_at_k(retrieved, gold_ids, top_k))
        p5.append(precision_at_k(retrieved, gold_ids, top_k))
        mrr_vals.append(mrr(retrieved, gold_ids))

    return {
        "method": "dense_only",
        "count": len(cases),
        "recall_at_5": round(float(np.mean(r5)), 4) if r5 else 0,
        "precision_at_5": round(float(np.mean(p5)), 4) if p5 else 0,
        "mrr": round(float(np.mean(mrr_vals)), 4) if mrr_vals else 0,
    }


def eval_bm25(
    bm25_corpus_chunks: list[dict],
    bm25,
    cases: list[dict],
    top_k: int = 5,
) -> dict:
    """Evaluate BM25-only retrieval."""
    r5, p5, mrr_vals = [], [], []
    
    for case in cases:
        query = case["query"]
        gold_id = gold_id_to_corpus_id(case["gold_text_id"])
        gold_ids = [gold_id]

        scores = bm25.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        retrieved = [
            candidate_global_id(bm25_corpus_chunks[i])
            for i in top_idx
        ]

        r5.append(recall_at_k(retrieved, gold_ids, top_k))
        p5.append(precision_at_k(retrieved, gold_ids, top_k))
        mrr_vals.append(mrr(retrieved, gold_ids))

    return {
        "method": "bm25_only",
        "count": len(cases),
        "recall_at_5": round(float(np.mean(r5)), 4) if r5 else 0,
        "precision_at_5": round(float(np.mean(p5)), 4) if p5 else 0,
        "mrr": round(float(np.mean(mrr_vals)), 4) if mrr_vals else 0,
    }


def eval_hybrid(
    embedder: TextEmbedder,
    faiss_idx: FaissTextIndex,
    bm25_corpus_chunks: list[dict],
    bm25,
    cases: list[dict],
    top_k: int = 5,
    rrf_k: int = 60,
) -> dict:
    """Evaluate hybrid (dense + BM25 + RRF) retrieval."""
    r5, p5, mrr_vals = [], [], []
    
    for case in cases:
        query = case["query"]
        gold_id = gold_id_to_corpus_id(case["gold_text_id"])
        gold_ids = [gold_id]

        # Dense results
        qvec = embedder.encode_one(query)
        dense_results = faiss_idx.search(qvec, top_k=20)
        dense_ids = [candidate_global_id(r[0]) for r in dense_results]

        # BM25 results
        scores = bm25.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:20]
        sparse_ids = [
            candidate_global_id(bm25_corpus_chunks[i])
            for i in top_idx
        ]

        # RRF fusion
        rrf_scores: dict[str, float] = {}
        for rank, gid in enumerate(dense_ids, 1):
            rrf_scores[gid] = rrf_scores.get(gid, 0) + rrf_score(rank, rrf_k)
        for rank, gid in enumerate(sparse_ids, 1):
            rrf_scores[gid] = rrf_scores.get(gid, 0) + rrf_score(rank, rrf_k)

        fused = sorted(rrf_scores, key=lambda g: rrf_scores[g], reverse=True)[:top_k]

        r5.append(recall_at_k(fused, gold_ids, top_k))
        p5.append(precision_at_k(fused, gold_ids, top_k))
        mrr_vals.append(mrr(fused, gold_ids))

    return {
        "method": "hybrid_rrf",
        "count": len(cases),
        "recall_at_5": round(float(np.mean(r5)), 4) if r5 else 0,
        "precision_at_5": round(float(np.mean(p5)), 4) if p5 else 0,
        "mrr": round(float(np.mean(mrr_vals)), 4) if mrr_vals else 0,
    }


def main():
    setup_logging()
    ensure_dirs()
    start = time.time()

    logger.info("=" * 60)
    logger.info("M2a Baseline Retrieval Evaluation")
    logger.info("=" * 60)

    # Check prerequisites
    if not FAISS_INDEX_PATH.exists():
        logger.error(f"FAISS index not found at {FAISS_INDEX_PATH}")
        logger.error("Run 'python scripts/run_m2_text_index.py' first.")
        sys.exit(1)

    # Load resources
    logger.info("Loading FAISS index ...")
    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    faiss_idx.load(FAISS_INDEX_PATH, FAISS_META_PATH)
    logger.info(f"  FAISS: {faiss_idx.size} vectors")

    logger.info("Loading BM25 index ...")
    bm25_chunks = []
    with open(config.UNIFIED_CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            bm25_chunks.append(json.loads(line))
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)
    logger.info(f"  BM25: {len(bm25_chunks)} chunks")

    logger.info("Loading embedding model ...")
    embedder = TextEmbedder()

    logger.info("Loading eval cases ...")
    cases = load_eval_cases()

    if not cases:
        logger.warning("No text eval cases with gold_text_id found. Skipping evaluation.")
        logger.warning("Consider creating eval cases with matching global_ids.")
        sys.exit(0)

    # Run evaluations
    logger.info("\n--- Evaluating dense-only ---")
    dense_result = eval_dense(embedder, faiss_idx, cases)
    logger.info(f"  Recall@5={dense_result['recall_at_5']}, P@5={dense_result['precision_at_5']}, MRR={dense_result['mrr']}")

    logger.info("\n--- Evaluating BM25-only ---")
    bm25_result = eval_bm25(bm25_chunks, bm25, cases)
    logger.info(f"  Recall@5={bm25_result['recall_at_5']}, P@5={bm25_result['precision_at_5']}, MRR={bm25_result['mrr']}")

    logger.info("\n--- Evaluating hybrid (dense + BM25 + RRF) ---")
    hybrid_result = eval_hybrid(embedder, faiss_idx, bm25_chunks, bm25, cases)
    logger.info(f"  Recall@5={hybrid_result['recall_at_5']}, P@5={hybrid_result['precision_at_5']}, MRR={hybrid_result['mrr']}")

    # Save report
    elapsed = time.time() - start
    report = {
        "pipeline": "M2a_baseline_eval",
        "elapsed_seconds": round(elapsed, 1),
        "eval_cases_total": len(cases),
        "results": {
            "dense_only": dense_result,
            "bm25_only": bm25_result,
            "hybrid_rrf": hybrid_result,
        },
        "thresholds": {
            "text_dense_recall5_min": 0.5,
            "text_dense_pass": dense_result["recall_at_5"] > 0.5,
            "hybrid_better_than_dense": hybrid_result["recall_at_5"] > dense_result["recall_at_5"],
        },
    }

    report_path = config.REPORTS_DIR / "m2_baseline.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"M2a Baseline Evaluation DONE in {elapsed:.1f}s")
    logger.info(f"  Dense Recall@5    : {dense_result['recall_at_5']}  {'PASS' if dense_result['recall_at_5'] > 0.5 else 'BELOW TARGET'}")
    logger.info(f"  BM25 Recall@5     : {bm25_result['recall_at_5']}")
    logger.info(f"  Hybrid Recall@5   : {hybrid_result['recall_at_5']}  {'BETTER' if hybrid_result['recall_at_5'] > dense_result['recall_at_5'] else 'NOT BETTER'}")
    logger.info(f"  Report saved      : {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
