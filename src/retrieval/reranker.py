"""
retrieval/reranker.py — Cross-encoder reranking wrapper.
"""
from __future__ import annotations

import logging

import config
from src.schema import CandidateItem

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Rerank candidates using a cross-encoder model."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.RERANKER_MODEL
        self.model = None

    def load(self):
        if self.model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading reranker: {self.model_name}")
            self.model = CrossEncoder(self.model_name)
        return self.model

    def rerank(self, query: str, candidates: list[CandidateItem], top_k: int = 5) -> list[CandidateItem]:
        if not candidates:
            return []
        model = self.load()
        pairs = [(query, c.text_snippet or "") for c in candidates]
        scores = model.predict(pairs, batch_size=config.RERANK_BATCH_SIZE)
        for c, s in zip(candidates, scores):
            c.score = float(s)
        return sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]
