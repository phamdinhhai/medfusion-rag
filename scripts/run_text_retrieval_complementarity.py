"""
scripts/run_text_retrieval_complementarity.py

Analyze complementarity between dense FAISS retrieval and BM25 retrieval.

This script is intended for defense/readiness documentation. It does not
replace the official M2 baseline; it explains why both dense and sparse
retrievers are useful even when their aggregate Recall@5 values are close.

Output:
  reports/text_retrieval_complementarity.json
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eval.id_mapping import candidate_global_id, gold_id_to_corpus_id
from src.indexing.faiss_index import FaissTextIndex
from src.indexing.text_embedder import TextEmbedder

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
REPORT_PATH = config.REPORTS_DIR / "text_retrieval_complementarity.json"


def load_text_cases() -> list[dict]:
    with open(config.EVAL_CASES_FINAL, encoding="utf-8") as f:
        cases = json.load(f)
    return [
        c for c in cases
        if c.get("modality", "") in ("text", "text_only", "") and c.get("gold_text_id")
    ]


def load_bm25_resources() -> tuple[list[dict], object]:
    chunks = []
    with open(config.UNIFIED_CORPUS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    with open(INDEX_DIR / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return chunks, bm25


def dense_ids(embedder: TextEmbedder, index: FaissTextIndex, query: str, top_k: int) -> list[str]:
    qvec = embedder.encode_one(query)
    return [candidate_global_id(meta) for meta, _score in index.search(qvec, top_k=top_k)]


def bm25_ids(chunks: list[dict], bm25, query: str, top_k: int) -> list[str]:
    scores = bm25.get_scores(query.lower().split())
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [candidate_global_id(chunks[i]) for i in top_idx]


def case_bucket(dense_hit: bool, bm25_hit: bool) -> str:
    if dense_hit and bm25_hit:
        return "both_hit"
    if dense_hit and not bm25_hit:
        return "dense_only_hit"
    if bm25_hit and not dense_hit:
        return "bm25_only_hit"
    return "both_miss"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    config.ensure_dirs()
    start = time.time()

    cases = load_text_cases()
    logger.info("Loaded text cases: %s", len(cases))

    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    faiss_idx.load(INDEX_DIR / "text_faiss.index", INDEX_DIR / "text_meta.jsonl")
    embedder = TextEmbedder()
    bm25_chunks, bm25 = load_bm25_resources()

    top_k = 5
    buckets: dict[str, list[dict]] = {
        "both_hit": [],
        "dense_only_hit": [],
        "bm25_only_hit": [],
        "both_miss": [],
    }

    for i, case in enumerate(cases):
        query = case["query"]
        gold_id = gold_id_to_corpus_id(case["gold_text_id"])
        dense_top = dense_ids(embedder, faiss_idx, query, top_k)
        bm25_top = bm25_ids(bm25_chunks, bm25, query, top_k)
        dense_hit = gold_id in dense_top
        bm25_hit = gold_id in bm25_top
        bucket = case_bucket(dense_hit, bm25_hit)
        buckets[bucket].append({
            "case_index": i,
            "dataset": case.get("dataset") or case.get("dataset_hint"),
            "query": query[:600],
            "gold_text_id_raw": case.get("gold_text_id"),
            "gold_text_id": gold_id,
            "dense_top5": dense_top,
            "bm25_top5": bm25_top,
        })
        if (i + 1) % 50 == 0:
            logger.info("Processed %s/%s", i + 1, len(cases))

    counts = {name: len(rows) for name, rows in buckets.items()}
    total = len(cases)
    report = {
        "pipeline": "text_retrieval_complementarity",
        "top_k": top_k,
        "case_count": total,
        "counts": counts,
        "rates": {name: round(count / total, 4) if total else 0.0 for name, count in counts.items()},
        "interpretation": {
            "dense_only_hit": (
                "Cases where semantic dense retrieval found the gold chunk while BM25 missed. "
                "These justify keeping BGE/FAISS for paraphrase and semantic matching."
            ),
            "bm25_only_hit": (
                "Cases where lexical BM25 found the gold chunk while dense missed. "
                "These justify keeping BM25 as a terminology/exact-match fallback."
            ),
            "both_hit": "Cases where both methods agree; this increases confidence in retrieved evidence.",
            "both_miss": "Cases requiring better query expansion, reranking, or corpus coverage.",
        },
        "defense_answer": (
            "BM25 is competitive on this benchmark, but dense and sparse retrievers are complementary. "
            "The system keeps BGE/FAISS for semantic matching and scalability, while BM25 remains a strong fallback "
            "for exact medical terminology."
        ),
        "examples": {name: rows[:5] for name, rows in buckets.items()},
        "elapsed_seconds": round(time.time() - start, 1),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Report written: %s", REPORT_PATH)
    logger.info("Counts: %s", counts)


if __name__ == "__main__":
    main()
