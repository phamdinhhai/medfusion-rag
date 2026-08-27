"""
scripts/analyze_bioasq_failures.py — Inspect BioASQ retrieval failures.

Outputs:
  reports/bioasq_failure_analysis.json

Purpose:
  - Check whether gold text appears in BM25/Dense top 5/20/50/100
  - Save top retrieved examples for failed cases
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config
from src.eval.id_mapping import candidate_global_id, gold_id_to_corpus_id
from src.indexing.faiss_index import FaissTextIndex
from src.indexing.text_embedder import TextEmbedder

logger = logging.getLogger(__name__)
INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH = INDEX_DIR / "text_meta.jsonl"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def hit_rank(ids: list[str], gold: str) -> int | None:
    try:
        return ids.index(gold) + 1
    except ValueError:
        return None


def summarize_ranks(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "count": n,
        "hit_at_5": sum(r is not None and r <= 5 for r in ranks),
        "hit_at_20": sum(r is not None and r <= 20 for r in ranks),
        "hit_at_50": sum(r is not None and r <= 50 for r in ranks),
        "hit_at_100": sum(r is not None and r <= 100 for r in ranks),
        "recall_at_5": round(sum(r is not None and r <= 5 for r in ranks) / n, 4) if n else 0,
        "recall_at_20": round(sum(r is not None and r <= 20 for r in ranks) / n, 4) if n else 0,
        "recall_at_50": round(sum(r is not None and r <= 50 for r in ranks) / n, 4) if n else 0,
        "recall_at_100": round(sum(r is not None and r <= 100 for r in ranks) / n, 4) if n else 0,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    config.ensure_dirs()

    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        all_cases = json.load(f)
    cases = [
        c for c in all_cases
        if c.get("dataset") == "bioasq"
        and c.get("modality", "") in ("text", "text_only", "")
        and c.get("gold_text_id")
    ]
    logger.info(f"BioASQ cases: {len(cases)}")

    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    faiss_idx.load(FAISS_INDEX_PATH, FAISS_META_PATH)

    bm25_chunks = load_jsonl(config.UNIFIED_CORPUS_PATH)
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)

    embedder = TextEmbedder()
    qvecs = embedder.encode([c["query"] for c in cases], batch_size=32)

    dense_ranks = []
    bm25_ranks = []
    failures = []

    for case, qvec in zip(cases, qvecs):
        query = case["query"]
        gold = gold_id_to_corpus_id(case["gold_text_id"])

        dense_results = faiss_idx.search(qvec, top_k=100)
        dense_ids = [candidate_global_id(r[0]) for r in dense_results]
        dense_rank = hit_rank(dense_ids, gold)
        dense_ranks.append(dense_rank)

        scores = bm25.get_scores(query.lower().split())
        top_idx = np.argpartition(scores, -100)[-100:]
        top_idx = sorted(top_idx, key=lambda i: scores[i], reverse=True)
        bm25_ids = [candidate_global_id(bm25_chunks[int(i)]) for i in top_idx]
        bm25_rank = hit_rank(bm25_ids, gold)
        bm25_ranks.append(bm25_rank)

        if (dense_rank is None or dense_rank > 5) and (bm25_rank is None or bm25_rank > 5):
            failures.append({
                "query": query,
                "gold_text_id": case["gold_text_id"],
                "gold_corpus_id": gold,
                "gold_answer": case.get("gold_answer"),
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
                "dense_top5": [
                    {
                        "id": candidate_global_id(meta),
                        "score": score,
                        "text": (meta.get("text") or meta.get("text_snippet") or "")[:500],
                    }
                    for meta, score in dense_results[:5]
                ],
                "bm25_top5": [
                    {
                        "id": candidate_global_id(bm25_chunks[int(i)]),
                        "score": float(scores[int(i)]),
                        "text": (bm25_chunks[int(i)].get("text") or "")[:500],
                    }
                    for i in top_idx[:5]
                ],
            })

    report = {
        "dataset": "bioasq",
        "cases": len(cases),
        "dense": summarize_ranks(dense_ranks),
        "bm25": summarize_ranks(bm25_ranks),
        "failures_top5_both": failures,
    }

    out_path = config.REPORTS_DIR / "bioasq_failure_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Dense: {report['dense']}")
    logger.info(f"BM25 : {report['bm25']}")
    logger.info(f"Both miss@5: {len(failures)}")
    logger.info(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
