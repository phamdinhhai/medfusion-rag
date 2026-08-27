"""
adapters/roco_adapter.py — Adapter for ROCO (Radiology Objects in COntext) dataset.

Schema: dataset, split, source_id, record_id, text, question, answer, image_path, metadata
Modality: image+caption (diverse: CT, MRI, X-ray, pathology, etc.)

Key feature: ROCO has CUI (UMLS Concept Unique Identifier) in metadata.
This is a structured medical concept signal — must be preserved for concept_filter tool.

CUI format in processed data: metadata.raw.cui = ["C0040405", ...]  (already a list)

Strategy:
  - text is the image caption (usually 1 sentence — keep as single chunk)
  - Separate CUI from metadata into top-level for easy access in index payload
  - Normalise image_path to absolute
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
    """Resolve image path to absolute."""
    if not image_path_raw:
        return None
    p = Path(image_path_raw)
    if p.is_absolute():
        return str(p)
    candidate = PROJECT_ROOT / p
    if candidate.exists():
        return str(candidate)
    return str((PROJECT_ROOT / p).resolve())


def _extract_cui(metadata: dict) -> list[str]:
    """
    Extract CUI list from record metadata.
    
    In processed ROCO, CUI lives at: metadata.raw.cui (already a list[str])
    """
    raw = metadata.get("raw", {})
    if not isinstance(raw, dict):
        return []
    cui = raw.get("cui", [])
    if isinstance(cui, list):
        return [str(c) for c in cui if c]
    if isinstance(cui, str):
        # Handle edge case where it was stored as string repr
        import ast
        try:
            parsed = ast.literal_eval(cui)
            if isinstance(parsed, list):
                return [str(c) for c in parsed if c]
        except Exception:
            return [cui] if cui else []
    return []


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from roco_processed.jsonl.
    
    CUI codes are preserved in metadata["cui"] for use in concept_filter tool.
    """
    count = 0
    skipped = 0
    cui_count = 0

    with open(processed_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[roco] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"roco-line-{line_no}")
            split = raw.get("split", "unknown")
            text = (raw.get("text") or "").strip()  # Caption

            if not text:
                logger.debug(f"[roco] Line {line_no}: empty caption, skipping")
                skipped += 1
                continue

            image_path = _resolve_image_path(raw.get("image_path"))
            metadata = raw.get("metadata", {})
            cui = _extract_cui(metadata)

            if cui:
                cui_count += 1

            # Enrich metadata with top-level cui for downstream access
            enriched_meta = dict(metadata)
            enriched_meta["cui"] = cui

            yield CanonicalRecord(
                dataset="roco",
                split=split,
                record_id=record_id,
                question=None,
                answer=None,
                text=text,
                image_path=image_path,
                modality="image_caption",
                metadata=enriched_meta,
            )
            count += 1

    logger.info(
        f"[roco] Loaded {count} records, skipped {skipped}, "
        f"{cui_count} records with CUI"
    )
