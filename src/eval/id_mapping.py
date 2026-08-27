"""
eval/id_mapping.py — Utilities for mapping eval gold IDs to corpus IDs.

The provided eval cases use historical IDs such as:
    medqa-text-medqa-test-0
while the unified corpus uses canonical parent IDs such as:
    medqa:test:test-0

This module centralizes conversion and coverage reporting so all evaluation
scripts measure against the same target IDs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

DATASET_NAMES = ["mimic_cxr", "vqa_rad", "pathvqa", "bioasq", "medqa", "roco"]
DATASET_NAMES.sort(key=len, reverse=True)

# Eval data uses train/test/validation for mimic_cxr, but processed corpus is main-only.
SPLIT_REMAP = {
    "mimic_cxr": {"train": "main", "test": "main", "validation": "main"},
}

# Some datasets encode the record_id with a dataset prefix in the unified corpus.
RECORD_ID_PREFIX_REMAP = {
    "pathvqa": "pathvqa",
}

KNOWN_SPLITS = ["validation", "train", "test", "main"]
LEGACY_RE = re.compile(
    r"^(?P<dataset>[a-zA-Z0-9_]+)-(?P<kind>text|image)-(?P=dataset)-(?P<split>validation|train|test|main)-(?P<num>.+)$"
)
CANONICAL_RE = re.compile(r"^(?P<dataset>[a-zA-Z0-9_]+):(?P<split>[^:]+):(?P<record_id>.+)$")


def is_legacy_gold_id(gold_id: str | None) -> bool:
    """Return True if the gold id is in the legacy eval format."""
    return bool(gold_id and LEGACY_RE.match(gold_id))


def is_canonical_id(gold_id: str | None) -> bool:
    """Return True if the ID already looks canonical."""
    return bool(gold_id and CANONICAL_RE.match(gold_id))


def gold_id_to_corpus_id(gold_text_id: str | None) -> str:
    """Convert eval `gold_text_id` to unified-corpus `parent_global_id`.

    Handles:
    - legacy IDs: medqa-text-medqa-test-0
    - canonical IDs: medqa:test:test-0
    - unknown values: returned unchanged for downstream inspection
    """
    if not gold_text_id:
        return ""

    if is_canonical_id(gold_text_id):
        return gold_text_id

    m = LEGACY_RE.match(gold_text_id)
    if m:
        dataset = m.group("dataset")
        split_name = m.group("split")
        number = m.group("num")
        actual_split = SPLIT_REMAP.get(dataset, {}).get(split_name, split_name)
        record_prefix = RECORD_ID_PREFIX_REMAP.get(dataset, actual_split)
        actual_record_id = f"{record_prefix}-{split_name}-{number}" if dataset in RECORD_ID_PREFIX_REMAP else f"{actual_split}-{number}"
        return f"{dataset}:{actual_split}:{actual_record_id}"

    # Backward-compatible fallback for old parser behavior.
    for dataset in DATASET_NAMES:
        prefix_text = f"{dataset}-text-{dataset}-"
        prefix_image = f"{dataset}-image-{dataset}-"
        for prefix in (prefix_text, prefix_image):
            if gold_text_id.startswith(prefix):
                remainder = gold_text_id[len(prefix):]
                if remainder.startswith(dataset + "-"):
                    remainder = remainder[len(dataset) + 1:]
                for split_name in KNOWN_SPLITS:
                    marker = split_name + "-"
                    if remainder.startswith(marker):
                        number = remainder[len(marker):]
                        actual_split = SPLIT_REMAP.get(dataset, {}).get(split_name, split_name)
                        record_prefix = RECORD_ID_PREFIX_REMAP.get(dataset, actual_split)
                        actual_record_id = f"{record_prefix}-{split_name}-{number}" if dataset in RECORD_ID_PREFIX_REMAP else f"{actual_split}-{number}"
                        return f"{dataset}:{actual_split}:{actual_record_id}"
                return f"{dataset}:unknown:{remainder}"

    return gold_text_id


def normalize_gold_id(gold_id: str | None) -> str:
    """Alias for gold_id_to_corpus_id for clearer script usage."""
    return gold_id_to_corpus_id(gold_id)


def normalize_gold_ids(gold_ids: Iterable[str | None]) -> list[str]:
    """Normalize a list of gold IDs and drop blanks."""
    return [x for x in (normalize_gold_id(g) for g in gold_ids) if x]


def candidate_global_id(candidate: dict) -> str:
    """Extract comparable corpus-level ID from a retrieval candidate metadata dict."""
    return candidate.get("parent_global_id") or candidate.get("global_id") or ""


def build_corpus_id_set(corpus_path: Path) -> set[str]:
    """Build set of parent_global_id values from unified_corpus.jsonl."""
    ids: set[str] = set()
    if not corpus_path.exists():
        return ids
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("parent_global_id") or row.get("global_id")
            if pid:
                ids.add(pid)
    return ids


def build_image_id_lookup(image_manifest_path: Path) -> dict[str, str]:
    """Build lookup from image filename/stem and raw ROCO ID to canonical global_id."""
    lookup: dict[str, str] = {}
    if not image_manifest_path.exists():
        return lookup
    with open(image_manifest_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            gid = row.get("global_id", "")
            image_path = row.get("image_path", "")
            if not gid or not image_path:
                continue
            p = Path(image_path)
            lookup[p.name] = gid
            lookup[p.stem] = gid
            # Common eval gold form: roco-image-ROCOv2_2023_train_000001
            lookup[f"{row.get('dataset')}-image-{p.stem}"] = gid
    return lookup


def mapping_coverage_report(eval_cases: list[dict], corpus_ids: set[str]) -> dict:
    """Compute mapping coverage for eval cases with gold IDs."""
    total_gold = 0
    mapped = 0
    exists = 0
    missing = []
    by_dataset: dict[str, dict] = {}

    for case in eval_cases:
        raw = case.get("gold_text_id") or case.get("gold_image_id") or case.get("gold_id")
        canonical = (
            case.get("gold_text_id_canonical")
            or case.get("gold_image_id_canonical")
            or (normalize_gold_id(raw) if raw else "")
        )
        if not raw and not canonical:
            continue
        total_gold += 1
        dataset = case.get("dataset") or case.get("dataset_hint") or "unknown"
        stats = by_dataset.setdefault(dataset, {"total": 0, "mapped": 0, "exists": 0})
        stats["total"] += 1
        if canonical and (canonical != raw or is_canonical_id(canonical)):
            mapped += 1
            stats["mapped"] += 1
        if canonical in corpus_ids:
            exists += 1
            stats["exists"] += 1
        else:
            missing.append({
                "raw": raw,
                "canonical": canonical,
                "dataset": dataset,
                "query": (case.get("query") or "")[:120],
            })

    return {
        "total_gold_ids": total_gold,
        "mapped_gold_ids": mapped,
        "existing_in_corpus": exists,
        "missing_in_corpus": total_gold - exists,
        "mapping_rate": round(mapped / total_gold, 4) if total_gold else 0.0,
        "existence_rate": round(exists / total_gold, 4) if total_gold else 0.0,
        "by_dataset": by_dataset,
        "missing_examples": missing[:50],
    }
