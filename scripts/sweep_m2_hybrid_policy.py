"""
scripts/sweep_m2_hybrid_policy.py — Sweep text retrieval policies.

Evaluates:
  - BM25-only
  - Dense-only
  - RRF hybrid with pool sizes and RRF_K values
  - Simple oracle-style dataset policy for diagnosis

Output:
  reports/m2_hybrid_policy_sweep.json
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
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


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rrf(rank: int, k: int) -> float:
    return 1.0 / (k + rank)


def summarize(rows: list[dict]) -> dict:
    by_ds = defaultdict(list)
    for row in rows:
        by_ds[row["dataset"]].append(row)

    def agg(items: list[dict]) -> dict:
        return {
            "count": len(items),
            "recall_at_5": round(float(np.mean([x["r5"] for x in items])), 4) if items else 0,
            "precision_at_5": round(float(np.mean([x["p5"] for x in items])), 4) if items else 0,
            "mrr": round(float(np.mean([x["mrr"] for x in items])), 4) if items else 0,
        }

    return {
        "overall": agg(rows),
        "per_dataset": {ds: agg(items) for ds, items in sorted(by_ds.items())},
    }


def metrics_row(dataset: str, retrieved: list[str], gold: str) -> dict:
    gold_ids = [gold]
    return {
        "dataset": dataset,
        "r5": recall_at_k(retrieved[:5], gold_ids, 5),
        "p5": precision_at_k(retrieved[:5], gold_ids, 5),
        "mrr": mrr(retrieved[:5], gold_ids),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    config.ensure_dirs()

    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        all_cases = json.load(f)
    cases = [
        c for c in all_cases
        if c.get("modality", "") in ("text", "text_only", "")
        and c.get("gold_text_id")
    ]
    logger.info(f"Text eval cases: {len(cases)}")

    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    faiss_idx.load(FAISS_INDEX_PATH, FAISS_META_PATH)

    bm25_chunks = load_jsonl(config.UNIFIED_CORPUS_PATH)
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)

    embedder = TextEmbedder()
    qvecs = embedder.encode([c["query"] for c in cases], batch_size=32)

    max_pool = 100
    prepared = []
    logger.info("Preparing dense/BM25 top lists ...")
    for idx, (case, qvec) in enumerate(zip(cases, qvecs), 1):
        if idx % 25 == 0:
            logger.info(f"  progress {idx}/{len(cases)}")
        query = case["query"]
        ds = case.get("dataset", "unknown")
        gold = gold_id_to_corpus_id(case["gold_text_id"])

        dense = faiss_idx.search(qvec, top_k=max_pool)
        dense_ids = [candidate_global_id(meta) for meta, _ in dense]

        scores = bm25.get_scores(query.lower().split())
        top_idx = np.argpartition(scores, -max_pool)[-max_pool:]
        top_idx = sorted(top_idx, key=lambda i: scores[i], reverse=True)
        bm25_ids = [candidate_global_id(bm25_chunks[int(i)]) for i in top_idx]

        prepared.append({
            "dataset": ds,
            "gold": gold,
            "dense_ids": dense_ids,
            "bm25_ids": bm25_ids,
        })

    results = {}

    for method in ["dense", "bm25"]:
        rows = []
        for item in prepared:
            ids = item["dense_ids"] if method == "dense" else item["bm25_ids"]
            rows.append(metrics_row(item["dataset"], ids, item["gold"]))
        results[method] = summarize(rows)

    for pool in [20, 50, 100]:
        for k in [10, 30, 60, 100]:
            rows = []
            for item in prepared:
                scores: dict[str, float] = {}
                for rank, gid in enumerate(item["dense_ids"][:pool], 1):
                    scores[gid] = scores.get(gid, 0.0) + rrf(rank, k)
                for rank, gid in enumerate(item["bm25_ids"][:pool], 1):
                    scores[gid] = scores.get(gid, 0.0) + rrf(rank, k)
                fused = sorted(scores, key=lambda gid: scores[gid], reverse=True)
                rows.append(metrics_row(item["dataset"], fused, item["gold"]))
            results[f"rrf_pool{pool}_k{k}"] = summarize(rows)

    # Simple hand-designed routing hypothesis from diagnostic results.
    rows = []
    for item in prepared:
        if item["dataset"] == "bioasq":
            # Hybrid improved BioASQ slightly in diagnostic.
            pool, k = 20, 60
            scores: dict[str, float] = {}
            for rank, gid in enumerate(item["dense_ids"][:pool], 1):
                scores[gid] = scores.get(gid, 0.0) + rrf(rank, k)
            for rank, gid in enumerate(item["bm25_ids"][:pool], 1):
                scores[gid] = scores.get(gid, 0.0) + rrf(rank, k)
            ids = sorted(scores, key=lambda gid: scores[gid], reverse=True)
        else:
            ids = item["bm25_ids"]
        rows.append(metrics_row(item["dataset"], ids, item["gold"]))
    results["dataset_policy_bioasq_hybrid_else_bm25"] = summarize(rows)

    ranked = sorted(
        ((name, data["overall"]) for name, data in results.items()),
        key=lambda x: (x[1]["recall_at_5"], x[1]["mrr"]),
        reverse=True,
    )

    report = {
        "eval_cases": len(cases),
        "ranked_overall": [{"method": name, **metrics} for name, metrics in ranked],
        "results": results,
    }

    out_path = config.REPORTS_DIR / "m2_hybrid_policy_sweep.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Top policies:")
    for name, metrics in ranked[:10]:
        logger.info(f"  {name}: {metrics}")
    logger.info(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
