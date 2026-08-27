"""
indexing/text_indexer.py — Index text chunks into Qdrant.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from qdrant_client.models import PointStruct

import config
from src.indexing.qdrant_manager import QdrantManager
from src.indexing.text_embedder import TextEmbedder

logger = logging.getLogger(__name__)


class TextIndexer:
    """Builds/updates the `text_chunks` Qdrant collection."""

    def __init__(self, qdrant: QdrantManager | None = None, embedder: TextEmbedder | None = None):
        self.qdrant = qdrant or QdrantManager()
        self.embedder = embedder or TextEmbedder()

    def index_file(self, corpus_path: Path, batch_size: int | None = None, limit: int | None = None) -> int:
        """Index chunks from unified_corpus.jsonl into Qdrant."""
        self.qdrant.create_text_collection(recreate=False)
        batch_size = batch_size or config.TEXT_BATCH_SIZE
        total = 0
        batch = []

        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                if limit and total >= limit:
                    break
                batch.append(json.loads(line))
                if len(batch) >= batch_size:
                    self._upsert_batch(batch, start_id=total)
                    total += len(batch)
                    batch = []

        if batch:
            self._upsert_batch(batch, start_id=total)
            total += len(batch)

        logger.info(f"Indexed {total} text chunks")
        return total

    def _upsert_batch(self, chunks: list[dict], start_id: int) -> None:
        texts = [c["text"] for c in chunks]
        vectors = self.embedder.encode(texts)
        points = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            payload = dict(chunk)
            points.append(PointStruct(id=start_id + i, vector=vec.tolist(), payload=payload))
        self.qdrant.client.upsert(collection_name=config.QDRANT_COLLECTION_TEXT, points=points)
