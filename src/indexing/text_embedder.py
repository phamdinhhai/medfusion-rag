"""
indexing/text_embedder.py — Text embedding wrapper.

Default model: BAAI/bge-base-en-v1.5 (768-dim).
Provides a clean batch_encode API used by TextIndexer and retrievers.
"""
from __future__ import annotations

import logging
from typing import Iterable, List

import numpy as np

import config

logger = logging.getLogger(__name__)


class TextEmbedder:
    """SentenceTransformer-based text embedding wrapper."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or config.TEXT_EMBEDDING_MODEL
        self.device = device or config.DEVICE
        self.model = None

    def load(self):
        """Lazy-load the embedding model."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading text embedding model: {self.model_name} on {self.device}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
        return self.model

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """Encode a batch of texts into normalized dense vectors."""
        model = self.load()
        return model.encode(
            texts,
            batch_size=batch_size or config.TEXT_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode([text])[0]
