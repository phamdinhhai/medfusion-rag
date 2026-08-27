"""
adapters/mimic_cxr_adapter.py — Adapter for MIMIC-CXR dataset.

Schema: dataset, split, source_id, record_id, text, question, answer, image_path, metadata
Modality: report+image (chest X-ray reports: Findings + Impression)

Key characteristics observed from data inspection:
  - text field = Findings text + "\\n" + Impression text (no explicit FINDINGS:/IMPRESSION: markers)
  - Findings: multiple sentences, each typically describes one organ/finding
  - Impression: shorter summary after the newline separator
  - This is the largest dataset (30,633 records) — needs efficient batch processing
  - CRITICAL for fine-grained: each sentence in Findings may describe a different organ/condition
    → must chunk at sentence level to prove fine-grained retrieval value

Strategy:
  1. Detect Findings/Impression boundary at "\\n" separator
  2. Mark sections in metadata for downstream chunk strategy
  3. Normalise image_path to absolute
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


def _detect_sections(text: str) -> dict:
    """
    Detect Findings and Impression sections in MIMIC-CXR report text.
    
    Observed pattern: Findings\\nImpression (separated by newline).
    The Findings section is typically longer (multi-sentence), and
    the Impression is a concise summary.
    
    Returns dict with 'findings', 'impression', 'has_sections'.
    """
    lines = text.split("\n")
    
    if len(lines) >= 2:
        # Last non-empty line is typically Impression
        findings_parts = []
        impression_parts = []
        found_break = False
        
        # Simple heuristic: the last meaningful paragraph is Impression
        # Everything before is Findings
        non_empty_lines = [l.strip() for l in lines if l.strip()]
        
        if len(non_empty_lines) >= 2:
            # Last line/section is impression
            impression_text = non_empty_lines[-1]
            findings_text = " ".join(non_empty_lines[:-1])
            
            return {
                "findings": findings_text,
                "impression": impression_text,
                "has_sections": True,
            }
    
    return {
        "findings": text,
        "impression": "",
        "has_sections": False,
    }


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from mimic_cxr_processed.jsonl.
    
    Enriches metadata with detected Findings/Impression sections
    for downstream sentence-level chunking.
    """
    count = 0
    skipped = 0
    sectioned_count = 0

    with open(processed_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[mimic_cxr] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"mimic_cxr-line-{line_no}")
            split = raw.get("split", "unknown")
            text = (raw.get("text") or "").strip()

            if not text:
                logger.debug(f"[mimic_cxr] Line {line_no}: empty text, skipping")
                skipped += 1
                continue

            image_path = _resolve_image_path(raw.get("image_path"))
            metadata = raw.get("metadata", {})

            # Detect sections
            sections = _detect_sections(text)
            if sections["has_sections"]:
                sectioned_count += 1

            # Enrich metadata with section info for chunker
            enriched_meta = dict(metadata)
            enriched_meta["sections"] = sections

            yield CanonicalRecord(
                dataset="mimic_cxr",
                split=split,
                record_id=record_id,
                question=None,
                answer=None,
                text=text,
                image_path=image_path,
                modality="report_image",
                metadata=enriched_meta,
            )
            count += 1

    logger.info(
        f"[mimic_cxr] Loaded {count} records, skipped {skipped}, "
        f"{sectioned_count} records with detected sections"
    )
