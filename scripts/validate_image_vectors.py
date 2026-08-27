"""
scripts/validate_image_vectors.py — Validate downloaded Kaggle image embeddings.

Expected files after running notebooks/kaggle_image_embedding.py on Kaggle:
  - image_vectors.npy
  - image_meta_indexed.jsonl

Usage:
  python scripts/validate_image_vectors.py \
      --vectors path/to/image_vectors.npy \
      --meta path/to/image_meta_indexed.jsonl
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

logger = logging.getLogger(__name__)


def count_jsonl(path: Path) -> int:
    count = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def sample_jsonl(path: Path, n: int = 3) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= n:
                    break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate image vectors and metadata")
    parser.add_argument("--vectors", required=True, help="Path to image_vectors.npy")
    parser.add_argument("--meta", required=True, help="Path to image_meta_indexed.jsonl")
    parser.add_argument("--expected-dim", type=int, default=config.IMAGE_EMBEDDING_DIM)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    vec_path = Path(args.vectors)
    meta_path = Path(args.meta)

    if not vec_path.exists():
        logger.error(f"Missing vectors file: {vec_path}")
        sys.exit(1)
    if not meta_path.exists():
        logger.error(f"Missing metadata file: {meta_path}")
        sys.exit(1)

    vectors = np.load(str(vec_path), mmap_mode="r")
    logger.info(f"vectors shape: {vectors.shape}")
    logger.info(f"vectors dtype : {vectors.dtype}")

    if vectors.ndim != 2:
        logger.error(f"Expected 2D matrix, got ndim={vectors.ndim}")
        sys.exit(1)
    if vectors.shape[1] != args.expected_dim:
        logger.error(f"Expected dim={args.expected_dim}, got {vectors.shape[1]}")
        sys.exit(1)
    if vectors.dtype not in (np.float16, np.float32, np.float64):
        logger.error(f"Unexpected vector dtype: {vectors.dtype}")
        sys.exit(1)

    meta_count = count_jsonl(meta_path)
    logger.info(f"metadata rows : {meta_count}")
    if vectors.shape[0] != meta_count:
        logger.error(f"Vector count {vectors.shape[0]} != metadata rows {meta_count}")
        sys.exit(1)

    # Sample finite/norm checks without loading full matrix into RAM.
    sample_n = min(1024, vectors.shape[0])
    sample = np.asarray(vectors[:sample_n], dtype=np.float32)
    if not np.isfinite(sample).all():
        logger.error("Non-finite values detected in sample")
        sys.exit(1)
    norms = np.linalg.norm(sample, axis=1)
    logger.info(f"sample norm mean/std/min/max: {norms.mean():.4f}/{norms.std():.4f}/{norms.min():.4f}/{norms.max():.4f}")

    rows = sample_jsonl(meta_path)
    required = ["global_id", "dataset", "image_path"]
    missing = []
    for i, row in enumerate(rows):
        for key in required:
            if key not in row:
                missing.append((i, key))
    if missing:
        logger.error(f"Sample metadata missing required fields: {missing}")
        sys.exit(1)

    logger.info("Validation PASS")


if __name__ == "__main__":
    main()
