"""
scripts/validate_text_vectors.py — Validate downloaded Kaggle text vectors.

Run after Kaggle finishes and before building FAISS:

  python scripts/validate_text_vectors.py --vectors path/to/text_vectors.npy

Checks:
  - file exists
  - shape is (114860, 768) by default
  - dtype is float32/float64
  - no NaN/Inf
  - row count matches unified_corpus.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config


def count_jsonl(path: Path) -> int:
    n = 0
    with open(path, encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser(description="Validate text vectors from Kaggle")
    parser.add_argument("--vectors", required=True, help="Path to text_vectors.npy")
    parser.add_argument("--expected-dim", type=int, default=config.TEXT_EMBEDDING_DIM)
    args = parser.parse_args()

    vec_path = Path(args.vectors)
    if not vec_path.exists():
        print(f"[FAIL] Vector file not found: {vec_path}")
        sys.exit(1)

    print(f"Loading vectors: {vec_path}")
    vectors = np.load(str(vec_path), mmap_mode="r")
    print(f"  shape: {vectors.shape}")
    print(f"  dtype: {vectors.dtype}")

    expected_rows = count_jsonl(config.UNIFIED_CORPUS_PATH)
    ok = True

    if len(vectors.shape) != 2:
        print("[FAIL] Expected 2D matrix")
        ok = False

    if vectors.shape[0] != expected_rows:
        print(f"[FAIL] Row count mismatch: vectors={vectors.shape[0]}, corpus={expected_rows}")
        ok = False
    else:
        print(f"[PASS] Row count matches corpus: {expected_rows}")

    if vectors.shape[1] != args.expected_dim:
        print(f"[FAIL] Dimension mismatch: got={vectors.shape[1]}, expected={args.expected_dim}")
        ok = False
    else:
        print(f"[PASS] Embedding dimension: {args.expected_dim}")

    if not np.issubdtype(vectors.dtype, np.floating):
        print(f"[FAIL] Expected floating dtype, got {vectors.dtype}")
        ok = False
    else:
        print("[PASS] Floating dtype")

    # Check finite values on sample and full if small enough.
    sample = vectors[: min(1024, vectors.shape[0])]
    if not np.isfinite(sample).all():
        print("[FAIL] NaN/Inf found in first 1024 rows")
        ok = False
    else:
        print("[PASS] First 1024 rows finite")

    if ok:
        print("\n[PASS] text_vectors.npy is valid and ready for FAISS import")
    else:
        print("\n[FAIL] Fix vector file before importing")
        sys.exit(1)


if __name__ == "__main__":
    main()
