"""
pipeline/build_image_manifest.py — Build unified image manifest from all multimodal datasets.

Collects all images from 4 multimodal datasets (vqa_rad, pathvqa, roco, mimic_cxr)
into a single `image_manifest.jsonl` file for downstream image embedding.

Each entry in the manifest contains:
- global_id, dataset, split
- image_path (absolute, verified to exist)
- caption_or_qa_text (associated text for cross-modal linking)
- cui (if available, from ROCO)
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterable, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.schema import CanonicalRecord, ImageManifestRecord

logger = logging.getLogger(__name__)


def build_manifest(
    records: Iterable[CanonicalRecord],
) -> List[ImageManifestRecord]:
    """
    Build image manifest from CanonicalRecords.
    Only includes records that have image_path and whose image file exists.
    """
    manifest: List[ImageManifestRecord] = []
    missing_images = 0
    total_with_path = 0

    for record in records:
        if not record.image_path:
            continue

        total_with_path += 1
        image_path = Path(record.image_path)

        if not image_path.exists():
            missing_images += 1
            if missing_images <= 5:
                logger.warning(f"Image not found: {image_path} (record {record.global_id})")
            continue

        # Extract CUI from metadata
        cui = record.metadata.get("cui", [])
        if not isinstance(cui, list):
            cui = []

        # Build caption/QA text
        if record.question and record.answer:
            caption_text = f"{record.question} — {record.answer}"
        elif record.question:
            caption_text = record.question
        else:
            caption_text = record.text[:200]  # First 200 chars of text as caption

        manifest.append(
            ImageManifestRecord(
                global_id=record.global_id,
                dataset=record.dataset,
                split=record.split,
                image_path=str(image_path),
                caption_or_qa_text=caption_text,
                cui=cui,
                linked_text_global_id=record.global_id if record.modality == "report_image" else None,
                metadata=record.metadata,
            )
        )

    logger.info(
        f"Image manifest built: {len(manifest)} images "
        f"({total_with_path} with path, {missing_images} missing files)"
    )
    
    return manifest


def save_manifest(manifest: List[ImageManifestRecord], output_path: Path) -> None:
    """Save manifest to JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(item.model_dump_json() + "\n")
    
    logger.info(f"Image manifest saved to {output_path} ({len(manifest)} records)")
