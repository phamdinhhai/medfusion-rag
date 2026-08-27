"""
scripts/run_m2_bm25_quick.py — Build BM25 index only (fast, CPU, no model download).

BM25 can be built in ~30 seconds for 114K chunks.
Used for:
  1. Immediate baseline comparison while waiting for dense embedding
  2. Sparse component of hybrid RRF retrieval

Output:
  pipeline_output/indexes/bm25.pkl
  pipeline_output/indexes/bm25_meta.jsonl  (chunk metadata for score lookup)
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

from rank_bm25 import BM25Okapi
from tqdm import tqdm

import config
from config import ensure_dirs

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"
BM25_META_PATH   = INDEX_DIR / "bm25_meta.jsonl"


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    ensure_dirs()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("BM25 Index Build (fast, CPU-only)")
    logger.info("=" * 60)

    start = time.time()
    chunks: list[dict] = []
    tokenized: list[list[str]] = []
    meta_records: list[dict] = []

    logger.info(f"Loading corpus from {config.UNIFIED_CORPUS_PATH} ...")
    with open(config.UNIFIED_CORPUS_PATH, encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading corpus", unit="chunks"):
            c = json.loads(line)
            chunks.append(c)
            tokenized.append(c["text"].lower().split())
            meta_records.append({
                "chunk_id": c.get("chunk_id", ""),
                "parent_global_id": c.get("parent_global_id", ""),
                "global_id": c.get("parent_global_id", ""),
                "dataset": c.get("dataset", ""),
                "split": c.get("split", ""),
                "text": c["text"],
                "image_path": c.get("image_path"),
            })

    n = len(chunks)
    logger.info(f"Loaded {n} chunks. Building BM25 index ...")
    bm25 = BM25Okapi(tokenized)

    # Save BM25 model
    with open(BM25_PICKLE_PATH, "wb") as f:
        pickle.dump(bm25, f)

    # Save metadata for retrieval (parallel array to bm25 corpus)
    with open(BM25_META_PATH, "w", encoding="utf-8") as f:
        for m in meta_records:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    elapsed = time.time() - start
    logger.info(f"BM25 build DONE in {elapsed:.1f}s")
    logger.info(f"  Corpus size  : {n} chunks")
    logger.info(f"  BM25 pickle  : {BM25_PICKLE_PATH}")
    logger.info(f"  Meta jsonl   : {BM25_META_PATH}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
