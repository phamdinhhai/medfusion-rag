"""
scripts/run_m2_text_eval_by_dataset.py — Per-dataset dense/BM25/hybrid retrieval eval.

Uses already-built:
  - pipeline_output/indexes/text_faiss.index
  - pipeline_output/indexes/text_meta.jsonl
  - pipeline_output/indexes/bm25.pkl
  - pipeline_output/indexes/bm25_meta.jsonl

Output:
  reports/m2_text_eval_by_dataset.json
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config
from src.eval.id_mapping import candidate_global_id, gold_id_to_corpus_id
from src.eval.retrieval_eval import mrr, precision_at_k, recall_at_k
from src.indexing.faiss_index import FaissTextIndex
from src.indexing.text_embedder import TextEmbedder

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH = INDEX_DIR / "text_meta.jsonl"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"
BM25_META_PATH = INDEX_DIR / "bm25_meta.jsonl"


def setup_logging() -> None:
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def aggregate(rows: list[dict]) -> dict:
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)

    def summarize(items: list[dict]) -> dict:
        return {
            "count": len(items),
            "recall_at_5": round(float(np.mean([x["r5"] for x in items])), 4) if items else 0,
            "precision_at_5": round(float(np.mean([x["p5"] for x in items])), 4) if items else 0,
            "mrr": round(float(np.mean([x["mrr"] for x in items])), 4) if items else 0,
        }

    return {
        "overall": summarize(rows),
        "per_dataset": {ds: summarize(items) for ds, items in sorted(by_dataset.items())},
    }


def main() -> None:
    setup_logging()
    config.ensure_dirs()
    start = time.time()

    logger.info("Loading eval cases ...")
    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        all_cases = json.load(f)
    cases = [
        c for c in all_cases
        if c.get("modality", "") in ("text", "text_only", "")
        and c.get("gold_text_id")
    ]
    logger.info(f"Cases with gold_text_id: {len(cases)}")

    logger.info("Loading FAISS ...")
    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    faiss_idx.load(FAISS_INDEX_PATH, FAISS_META_PATH)

    logger.info("Loading BM25 ...")
    bm25_meta = load_jsonl(BM25_META_PATH)
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)

    logger.info("Loading embedder ...")
    embedder = TextEmbedder()

    logger.info("Batch encoding eval queries ...")
    query_vectors = embedder.encode([case["query"] for case in cases], batch_size=32)

    dense_rows = []
    bm25_rows = []
    hybrid_rows = []

    logger.info("Running per-dataset eval ...")
    for idx, (case, qvec) in enumerate(zip(cases, query_vectors), 1):
        if idx % 25 == 0:
            logger.info(f"  progress {idx}/{len(cases)}")

        query = case["query"]
        ds = case.get("dataset", "unknown")
        gold = gold_id_to_corpus_id(case.get("gold_text_id"))
        gold_ids = [gold]

        dense_results = faiss_idx.search(qvec, top_k=20)
        dense_ids20 = [candidate_global_id(r[0]) for r in dense_results]
        dense_ids5 = dense_ids20[:5]

        scores = bm25.get_scores(query.lower().split())
        top_idx = np.argpartition(scores, -20)[-20:]
        top_idx = sorted(top_idx, key=lambda i: scores[i], reverse=True)
        bm25_ids20 = [candidate_global_id(bm25_meta[int(i)]) for i in top_idx]
        bm25_ids5 = bm25_ids20[:5]

        rrf_scores: dict[str, float] = {}
        for rank, gid in enumerate(dense_ids20, 1):
            rrf_scores[gid] = rrf_scores.get(gid, 0.0) + rrf(rank, config.RRF_K)
        for rank, gid in enumerate(bm25_ids20, 1):
            rrf_scores[gid] = rrf_scores.get(gid, 0.0) + rrf(rank, config.RRF_K)
        hybrid_ids5 = sorted(rrf_scores, key=lambda gid: rrf_scores[gid], reverse=True)[:5]

        for rows, ids in [(dense_rows, dense_ids5), (bm25_rows, bm25_ids5), (hybrid_rows, hybrid_ids5)]:
            rows.append({
                "dataset": ds,
                "gold": gold,
                "r5": recall_at_k(ids, gold_ids, 5),
                "p5": precision_at_k(ids, gold_ids, 5),
                "mrr": mrr(ids, gold_ids),
            })

    report = {
        "pipeline": "M2_text_eval_by_dataset",
        "elapsed_seconds": round(time.time() - start, 1),
        "eval_cases_total": len(cases),
        "methods": {
            "dense_only": aggregate(dense_rows),
            "bm25_only": aggregate(bm25_rows),
            "hybrid_rrf": aggregate(hybrid_rows),
        },
    }

    out_path = config.REPORTS_DIR / "m2_text_eval_by_dataset.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for method, result in report["methods"].items():
        logger.info(f"\n{method}: {result['overall']}")
        for ds, metrics in result["per_dataset"].items():
            logger.info(f"  {ds}: {metrics}")

    logger.info(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
