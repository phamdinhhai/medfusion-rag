"""
adapters/pathvqa_adapter.py — Adapter for PathVQA dataset.

Schema: dataset, split, source_id, record_id, text, question, answer, image_path, metadata
Modality: image+QA (pathology images)

Strategy:
  - text field contains "question\nanswer" format
  - No text chunking — granularity at image level
  - image_path uses relative paths (data\pathvqa\images\...) — normalise to absolute
  - Domain pathology differs from radiology — embedding must be cross-domain aware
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
    candidate = PROJECT_ROOT / p
    if candidate.exists():
        return str(candidate)
    return str((PROJECT_ROOT / p).resolve())


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from pathvqa_processed.jsonl.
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
                logger.warning(f"[pathvqa] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"pathvqa-line-{line_no}")
            split = raw.get("split", "unknown")
            text_raw = (raw.get("text") or "").strip()
            question = (raw.get("question") or "").strip()
            answer = (raw.get("answer") or "").strip()

            # Text field in pathvqa contains "question\nanswer"
            # Parse question and answer from text if explicit fields are empty
            if text_raw and not question:
                parts = text_raw.split("\n", 1)
                question = parts[0].strip()
                if len(parts) > 1 and not answer:
                    answer = parts[1].strip()

            # Build final text
            if question and answer:
                text = f"{question}\n{answer}"
            elif question:
                text = question
            elif text_raw:
                text = text_raw
            else:
                logger.debug(f"[pathvqa] Line {line_no}: no text, skipping")
                skipped += 1
                continue

            image_path = _resolve_image_path(raw.get("image_path"))

            yield CanonicalRecord(
                dataset="pathvqa",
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

    logger.info(f"[pathvqa] Loaded {count} records, skipped {skipped}")
