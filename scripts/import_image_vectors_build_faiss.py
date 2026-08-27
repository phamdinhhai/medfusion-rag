"""
scripts/import_image_vectors_build_faiss.py — Import image_vectors.npy and build image FAISS index.

After running notebooks/kaggle_image_embedding.py and downloading:
  - image_vectors.npy
  - image_meta_indexed.jsonl
run this locally:

  python scripts/import_image_vectors_build_faiss.py \
      --vectors path/to/image_vectors.npy \
      --meta path/to/image_meta_indexed.jsonl

Output:
  pipeline_output/indexes/image_faiss.index
  pipeline_output/indexes/image_meta.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config
from config import ensure_dirs
from src.indexing.faiss_index import FaissImageIndex

logger = logging.getLogger(__name__)

INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
IMAGE_FAISS_INDEX_PATH = INDEX_DIR / "image_faiss.index"
IMAGE_META_PATH = INDEX_DIR / "image_meta.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def normalize_image_meta(records: list[dict]) -> list[dict]:
    """Normalize Kaggle image metadata into retrieval-friendly fields."""
    normalized = []
    for r in records:
        normalized.append({
            "global_id": r.get("global_id", ""),
            "parent_global_id": r.get("global_id", ""),
            "dataset": r.get("dataset", ""),
            "split": r.get("split", ""),
            "image_path": r.get("image_path", ""),
            "text": r.get("caption_or_qa_text", ""),
            "caption_or_qa_text": r.get("caption_or_qa_text", ""),
            "cui": r.get("cui", []),
            "linked_text_global_id": r.get("linked_text_global_id"),
            "metadata": r.get("metadata", {}),
        })
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Build image FAISS index from downloaded vectors")
    parser.add_argument("--vectors", required=True, help="Path to image_vectors.npy")
    parser.add_argument("--meta", required=True, help="Path to image_meta_indexed.jsonl")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    ensure_dirs()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    vec_path = Path(args.vectors)
    meta_path = Path(args.meta)

    logger.info(f"Loading image vectors: {vec_path}")
    vectors = np.load(str(vec_path)).astype(np.float32)
    logger.info(f"  vectors shape: {vectors.shape}")

    logger.info(f"Loading image metadata: {meta_path}")
    meta_raw = load_jsonl(meta_path)
    meta = normalize_image_meta(meta_raw)
    logger.info(f"  metadata records: {len(meta)}")

    if len(vectors) != len(meta):
        logger.error(f"Vector count ({len(vectors)}) != metadata count ({len(meta)})")
        sys.exit(1)

    idx = FaissImageIndex(dim=vectors.shape[1])
    idx.build_from_vectors(vectors, meta)
    idx.save(IMAGE_FAISS_INDEX_PATH, IMAGE_META_PATH)

    logger.info("Image FAISS index built")
    logger.info(f"  index: {IMAGE_FAISS_INDEX_PATH}")
    logger.info(f"  meta : {IMAGE_META_PATH}")
    logger.info(f"  size : {idx.size}")


if __name__ == "__main__":
    main()
