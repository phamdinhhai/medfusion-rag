"""
indexing/faiss_index.py — FAISS-based vector index (local, no Docker needed).

This is the local-first alternative to Qdrant. Runs entirely in-process,
persisted to disk as .faiss + .jsonl metadata.

Used for:
  - Dev/testing when Qdrant is not running
  - Kaggle environment (no Docker daemon)
  - Baseline retrieval measurements before Qdrant is set up
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

import config

logger = logging.getLogger(__name__)


class FaissTextIndex:
    """
    FAISS flat (exact) index for text chunk vectors.
    
    Stores:
      - vectors in a FAISS IndexFlatIP (inner product = cosine when normalized)
      - metadata in a parallel JSONL file (1 line per vector, same order)
    """

    def __init__(self, dim: int = config.TEXT_EMBEDDING_DIM):
        self.dim = dim
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: list[dict] = []

    def build_from_vectors(self, vectors: np.ndarray, metadata: list[dict]) -> None:
        """Build index from pre-computed vectors + metadata."""
        assert vectors.shape[0] == len(metadata), "Vector count must match metadata count"
        assert vectors.shape[1] == self.dim, f"Expected dim={self.dim}, got {vectors.shape[1]}"

        # Normalize for cosine similarity via inner product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        vectors_normed = vectors / norms

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vectors_normed.astype(np.float32))
        self.metadata = metadata
        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={self.dim}")

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[tuple[dict, float]]:
        """
        Search for top-k nearest neighbors.
        
        Returns list of (metadata_dict, similarity_score) tuples.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Normalize query
        qvec = query_vector.reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(qvec)
        if norm > 0:
            qvec = qvec / norm

        scores, indices = self.index.search(qvec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def save(self, index_path: Path, metadata_path: Path) -> None:
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save — build first")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(metadata_path, "w", encoding="utf-8") as f:
            for m in self.metadata:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        logger.info(f"Saved FAISS index to {index_path} ({self.index.ntotal} vectors)")

    def load(self, index_path: Path, metadata_path: Path) -> None:
        """Load FAISS index and metadata from disk."""
        self.index = faiss.read_index(str(index_path))
        self.metadata = []
        with open(metadata_path, encoding="utf-8") as f:
            for line in f:
                self.metadata.append(json.loads(line))
        logger.info(f"Loaded FAISS index from {index_path} ({self.index.ntotal} vectors)")

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index else 0


class FaissImageIndex(FaissTextIndex):
    """FAISS index for image vectors (same implementation, different default dim)."""

    def __init__(self, dim: int = config.IMAGE_EMBEDDING_DIM):
        super().__init__(dim=dim)
