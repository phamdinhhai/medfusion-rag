"""
scripts/import_vectors_build_faiss.py — Import text_vectors.npy and build FAISS index.

After running Kaggle embedding script and downloading text_vectors.npy,
run this script locally to build the FAISS index.

Usage:
  python scripts/import_vectors_build_faiss.py --vectors path/to/text_vectors.npy
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config
from config import ensure_dirs
from src.indexing.faiss_index import FaissTextIndex

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH  = INDEX_DIR / "text_meta.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", type=str, required=True, help="Path to text_vectors.npy")
    parser.add_argument("--corpus", type=str, default=str(config.UNIFIED_CORPUS_PATH))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    ensure_dirs()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()

    # Load vectors
    vec_path = Path(args.vectors)
    logger.info(f"Loading vectors from {vec_path} ...")
    vectors = np.load(str(vec_path)).astype(np.float32)
    logger.info(f"  Vectors shape: {vectors.shape}")

    # Load metadata from corpus
    logger.info(f"Loading corpus metadata from {args.corpus} ...")
    meta = []
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            meta.append({
                "chunk_id": c.get("chunk_id", ""),
                "parent_global_id": c.get("parent_global_id", ""),
                "global_id": c.get("parent_global_id", ""),
                "dataset": c.get("dataset", ""),
                "split": c.get("split", ""),
                "text": c.get("text", ""),
                "image_path": c.get("image_path"),
                "char_start": c.get("char_start"),
                "char_end": c.get("char_end"),
            })
    logger.info(f"  Corpus chunks: {len(meta)}")

    if len(vectors) != len(meta):
        logger.error(f"Vector count ({len(vectors)}) != corpus chunks ({len(meta)})")
        logger.error("Ensure vectors.npy was built from the same unified_corpus.jsonl")
        sys.exit(1)

    # Build FAISS index
    logger.info("Building FAISS index ...")
    idx = FaissTextIndex(dim=vectors.shape[1])
    idx.build_from_vectors(vectors, meta)
    idx.save(FAISS_INDEX_PATH, FAISS_META_PATH)

    elapsed = time.time() - start
    logger.info(f"FAISS index built and saved in {elapsed:.1f}s")
    logger.info(f"  Index path: {FAISS_INDEX_PATH}")
    logger.info(f"  Meta path : {FAISS_META_PATH}")
    logger.info(f"  Vectors   : {idx.size}")


if __name__ == "__main__":
    main()
