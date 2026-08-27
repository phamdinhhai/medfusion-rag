"""
scripts/search_text_cli.py — Quick local retrieval smoke test.

Supports:
  - BM25-only search immediately
  - dense FAISS search after text_faiss.index is available
  - hybrid RRF search after both BM25 and FAISS are available

Usage:
  python scripts/search_text_cli.py --query "What findings suggest pneumonia?" --method bm25
  python scripts/search_text_cli.py --query "carpal tunnel repair median nerve" --method dense
  python scripts/search_text_cli.py --query "What is the diagnosis?" --method hybrid --top-k 5
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config
from src.indexing.faiss_index import FaissTextIndex
from src.indexing.text_embedder import TextEmbedder
from src.eval.id_mapping import candidate_global_id

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"
BM25_META_PATH = INDEX_DIR / "bm25_meta.jsonl"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH = INDEX_DIR / "text_meta.jsonl"


def load_bm25():
    with open(BM25_PICKLE_PATH, "rb") as f:
        bm25 = pickle.load(f)
    meta = []
    with open(BM25_META_PATH, encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return bm25, meta


def search_bm25(query: str, top_k: int) -> list[tuple[dict, float]]:
    bm25, meta = load_bm25()
    scores = bm25.get_scores(query.lower().split())
    # np.argpartition is much faster than sorting all 114K documents
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = sorted(top_idx, key=lambda i: scores[i], reverse=True)
    return [(meta[int(i)], float(scores[int(i)])) for i in top_idx]


def search_dense(query: str, top_k: int) -> list[tuple[dict, float]]:
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"Dense FAISS index not found: {FAISS_INDEX_PATH}")
    idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    idx.load(FAISS_INDEX_PATH, FAISS_META_PATH)
    embedder = TextEmbedder()
    qvec = embedder.encode_one(query)
    return idx.search(qvec, top_k=top_k)


def rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def search_hybrid(query: str, top_k: int) -> list[tuple[dict, float]]:
    bm25_results = search_bm25(query, top_k=20)
    dense_results = search_dense(query, top_k=20)

    score_map: dict[str, float] = {}
    item_map: dict[str, dict] = {}

    for rank, (item, _) in enumerate(dense_results, 1):
        gid = candidate_global_id(item)
        score_map[gid] = score_map.get(gid, 0.0) + rrf(rank)
        item_map[gid] = item

    for rank, (item, _) in enumerate(bm25_results, 1):
        gid = candidate_global_id(item)
        score_map[gid] = score_map.get(gid, 0.0) + rrf(rank)
        item_map.setdefault(gid, item)

    fused_ids = sorted(score_map, key=lambda gid: score_map[gid], reverse=True)[:top_k]
    return [(item_map[gid], score_map[gid]) for gid in fused_ids]


def print_results(results: list[tuple[dict, float]]) -> None:
    for i, (item, score) in enumerate(results, 1):
        text = (item.get("text") or item.get("text_snippet") or "").replace("\n", " ")
        if len(text) > 260:
            text = text[:257] + "..."
        print(f"\n[{i}] score={score:.4f}")
        print(f"    id      : {candidate_global_id(item)}")
        print(f"    dataset : {item.get('dataset')} / split={item.get('split')}")
        print(f"    image   : {item.get('image_path') or '-'}")
        print(f"    text    : {text}")


def main():
    parser = argparse.ArgumentParser(description="Search text corpus from CLI")
    parser.add_argument("--query", required=True)
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.method == "bm25":
        results = search_bm25(args.query, args.top_k)
    elif args.method == "dense":
        results = search_dense(args.query, args.top_k)
    else:
        results = search_hybrid(args.query, args.top_k)

    print_results(results)


if __name__ == "__main__":
    main()
