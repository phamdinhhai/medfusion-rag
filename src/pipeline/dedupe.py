"""
pipeline/dedupe.py — Deduplication by global_id.

Ensures no duplicate chunks enter the unified corpus.
Logs dedupe statistics for M1 validation report.
"""
from __future__ import annotations

import logging
from typing import Iterable, List, Tuple

from src.schema import ChunkRecord

logger = logging.getLogger(__name__)


class Deduper:
    """
    Deduplicates ChunkRecords by global_id or chunk_id.
    
    Since global_id = f"{dataset}:{split}:{record_id}", cross-dataset
    collision is impossible by design. But within-dataset duplicates
    (e.g., the medqa audit anomaly) are caught here.
    """

    def __init__(self):
        self._seen_chunk_ids: set = set()
        self._seen_global_ids: set = set()
        self._dup_count = 0
        self._total_count = 0

    def dedupe(self, chunks: Iterable[ChunkRecord]) -> List[ChunkRecord]:
        """
        Remove duplicate chunks by chunk_id.
        
        Returns deduplicated list and logs stats.
        """
        unique_chunks = []

        for chunk in chunks:
            self._total_count += 1
            if chunk.chunk_id in self._seen_chunk_ids:
                self._dup_count += 1
                logger.debug(f"Duplicate chunk_id: {chunk.chunk_id}")
                continue
            self._seen_chunk_ids.add(chunk.chunk_id)
            self._seen_global_ids.add(chunk.parent_global_id)
            unique_chunks.append(chunk)

        return unique_chunks

    def stats(self) -> dict:
        """Return deduplication statistics."""
        return {
            "total_input": self._total_count,
            "unique_chunks": len(self._seen_chunk_ids),
            "unique_parent_records": len(self._seen_global_ids),
            "duplicates_removed": self._dup_count,
        }

    def report(self) -> str:
        """Return formatted report string."""
        s = self.stats()
        return (
            f"Deduplication Report:\n"
            f"  Total input chunks : {s['total_input']}\n"
            f"  Unique chunks      : {s['unique_chunks']}\n"
            f"  Unique records     : {s['unique_parent_records']}\n"
            f"  Duplicates removed : {s['duplicates_removed']}"
        )
