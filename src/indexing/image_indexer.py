"""
indexing/image_indexer.py — Index image embeddings into Qdrant.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from qdrant_client.models import PointStruct

import config
from src.indexing.qdrant_manager import QdrantManager
from src.indexing.image_embedder import ImageEmbedder

logger = logging.getLogger(__name__)


class ImageIndexer:
    """Builds/updates the `images` Qdrant collection."""

    def __init__(self, qdrant: QdrantManager | None = None, embedder: ImageEmbedder | None = None):
        self.qdrant = qdrant or QdrantManager()
        self.embedder = embedder or ImageEmbedder()

    def index_file(self, manifest_path: Path, batch_size: int | None = None, limit: int | None = None) -> int:
        """Index images from image_manifest.jsonl into Qdrant."""
        self.qdrant.create_image_collection(recreate=False)
        batch_size = batch_size or config.IMAGE_BATCH_SIZE
        total = 0
        batch = []

        with open(manifest_path, encoding="utf-8") as f:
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

        logger.info(f"Indexed {total} images")
        return total

    def _upsert_batch(self, records: list[dict], start_id: int) -> None:
        paths = [r["image_path"] for r in records]
        vectors = self.embedder.encode_images(paths)
        points = []
        for i, (record, vec) in enumerate(zip(records, vectors)):
            payload = dict(record)
            points.append(PointStruct(id=start_id + i, vector=vec.tolist(), payload=payload))
        self.qdrant.client.upsert(collection_name=config.QDRANT_COLLECTION_IMAGES, points=points)
