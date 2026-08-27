"""
indexing/qdrant_manager.py — Qdrant collection management.

Creates and manages the two core collections:
- text_chunks: dense vectors for fine-grained text chunks
- images: dense vectors for image/caption records

This module is intentionally isolated so Qdrant can be swapped for FAISS later
without changing retrieval/agent logic.
"""
from __future__ import annotations

import logging
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import config

logger = logging.getLogger(__name__)


class QdrantManager:
    """Thin wrapper around QdrantClient for collection lifecycle."""

    def __init__(self, host: str | None = None, port: int | None = None):
        self.host = host or config.QDRANT_HOST
        self.port = port or config.QDRANT_PORT
        self.client = QdrantClient(host=self.host, port=self.port)

    def create_text_collection(self, recreate: bool = False) -> None:
        """Create `text_chunks` collection if it does not exist."""
        self._create_collection(
            name=config.QDRANT_COLLECTION_TEXT,
            vector_size=config.TEXT_EMBEDDING_DIM,
            recreate=recreate,
        )

    def create_image_collection(self, recreate: bool = False) -> None:
        """Create `images` collection if it does not exist."""
        self._create_collection(
            name=config.QDRANT_COLLECTION_IMAGES,
            vector_size=config.IMAGE_EMBEDDING_DIM,
            recreate=recreate,
        )

    def create_all(self, recreate: bool = False) -> None:
        """Create both text and image collections."""
        self.create_text_collection(recreate=recreate)
        self.create_image_collection(recreate=recreate)

    def _create_collection(self, name: str, vector_size: int, recreate: bool = False) -> None:
        distance = Distance.COSINE
        existing = [c.name for c in self.client.get_collections().collections]

        if name in existing and not recreate:
            logger.info(f"Qdrant collection already exists: {name}")
            return

        if name in existing and recreate:
            logger.warning(f"Deleting existing Qdrant collection: {name}")
            self.client.delete_collection(name)

        logger.info(f"Creating Qdrant collection: {name} (dim={vector_size})")
        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )

    def count(self, collection_name: str) -> int:
        """Return number of points in a collection."""
        return self.client.count(collection_name=collection_name).count


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mgr = QdrantManager()
    mgr.create_all(recreate=False)
    print("text_chunks:", mgr.count(config.QDRANT_COLLECTION_TEXT))
    print("images     :", mgr.count(config.QDRANT_COLLECTION_IMAGES))
