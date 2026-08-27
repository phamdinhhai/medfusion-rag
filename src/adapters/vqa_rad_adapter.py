"""
adapters/vqa_rad_adapter.py — Adapter for VQA-RAD dataset.

Schema: dataset, split, source_id, record_id, text, question, answer, image_path, metadata
Modality: image+QA (short yes/no or single-word answers)

Strategy:
  - text field is the question (already short)
  - No text chunking — granularity is at image level
  - Normalise image_path to absolute Path
  - QA answers are short ("yes"/"no") — used for retrieval eval, not synthesis
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Generator

from src.schema import CanonicalRecord

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()


def _resolve_image_path(image_path_raw: str | None) -> str | None:
    """Resolve image path to absolute path, handling relative/absolute paths."""
    if not image_path_raw:
        return None
    p = Path(image_path_raw)
    if p.is_absolute():
        return str(p)
    # Try relative to project root
    candidate = PROJECT_ROOT / p
    if candidate.exists():
        return str(candidate)
    # Return as-is (will be caught by validator)
    return str(p.resolve())


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from vqa_rad_processed.jsonl.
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
                logger.warning(f"[vqa_rad] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"vqa_rad-line-{line_no}")
            split = raw.get("split", "unknown")
            question = (raw.get("question") or "").strip()
            answer = (raw.get("answer") or "").strip()
            text_raw = (raw.get("text") or "").strip()

            # Build text: prefer question + answer combo for richer context
            if question and answer:
                text = f"{question}\n{answer}"
            elif question:
                text = question
            elif text_raw:
                text = text_raw
            else:
                logger.debug(f"[vqa_rad] Line {line_no}: no question/text, skipping")
                skipped += 1
                continue

            image_path = _resolve_image_path(raw.get("image_path"))

            yield CanonicalRecord(
                dataset="vqa_rad",
                split=split,
                record_id=record_id,
                question=question or None,
                answer=answer or None,
                text=text,
                image_path=image_path,
                modality="image_qa",
                metadata=raw.get("metadata", {}),
            )
            count += 1

    logger.info(f"[vqa_rad] Loaded {count} records, skipped {skipped}")
