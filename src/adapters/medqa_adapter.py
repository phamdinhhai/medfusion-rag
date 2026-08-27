"""
adapters/medqa_adapter.py — Adapter for MedQA dataset.

Schema in processed JSONL:
  dataset, split, source_id, record_id, text, question, answer, image_path, metadata

Strategy: No chunking — each MCQ record is already short (question + answer as a unit).
Text field is already clean (no markers).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Generator

from src.schema import CanonicalRecord

logger = logging.getLogger(__name__)


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from medqa_processed.jsonl.
    
    Args:
        processed_path: Path to medqa_processed.jsonl
        
    Yields:
        CanonicalRecord for each record in the file.
    """
    count = 0
    skipped = 0

    with open(processed_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[medqa] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"medqa-line-{line_no}")
            split = raw.get("split", "unknown")
            text = (raw.get("text") or "").strip()
            question = (raw.get("question") or "").strip()
            answer = (raw.get("answer") or "").strip()

            # Combine question + answer into text if text is too short
            if not text and question:
                text = question
                if answer:
                    text += f"\n{answer}"

            if not text:
                logger.debug(f"[medqa] Line {line_no}: empty text, skipping")
                skipped += 1
                continue

            yield CanonicalRecord(
                dataset="medqa",
                split=split,
                record_id=record_id,
                question=question or None,
                answer=answer or None,
                text=text,
                image_path=None,    # medqa is text-only
                modality="text_only",
                metadata=raw.get("metadata", {}),
            )
            count += 1

    logger.info(f"[medqa] Loaded {count} records, skipped {skipped}")
