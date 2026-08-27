"""
pipeline/validate_output.py — Post-pipeline validation of M1 outputs.

Validates:
1. unified_corpus.jsonl exists with correct chunk count
2. image_manifest.jsonl exists with all image files on disk
3. All global_ids are unique
4. Log comparison against expected counts from PROJECT_GUIDE §2.1

This script produces `reports/m1_summary.json` — the M1 milestone artifact.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config

logger = logging.getLogger(__name__)

# Expected source record counts (for comparison)
EXPECTED_SOURCE_RECORDS = {
    "medqa":     12_723,
    "bioasq":    8_216,
    "vqa_rad":   2_244,
    "pathvqa":   3_600,
    "roco":      12_415,
    "mimic_cxr": 30_633,
}
EXPECTED_TOTAL_RECORDS = sum(EXPECTED_SOURCE_RECORDS.values())  # 69,831
EXPECTED_TOTAL_IMAGES = 2_244 + 3_600 + 12_415 + 30_633        # 48,892


def validate_unified_corpus(corpus_path: Path) -> dict:
    """Validate the unified_corpus.jsonl file."""
    result = {
        "path": str(corpus_path),
        "exists": corpus_path.exists(),
        "total_chunks": 0,
        "unique_chunk_ids": 0,
        "unique_parent_ids": 0,
        "by_dataset": {},
        "issues": [],
    }

    if not corpus_path.exists():
        result["issues"].append(f"File not found: {corpus_path}")
        return result

    chunk_ids = set()
    parent_ids = set()
    by_dataset: dict[str, int] = {}
    total = 0

    with open(corpus_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
                total += 1
                
                cid = chunk.get("chunk_id", "")
                pid = chunk.get("parent_global_id", "")
                ds = chunk.get("dataset", "unknown")

                if cid in chunk_ids:
                    result["issues"].append(f"Duplicate chunk_id at line {line_no}: {cid}")
                chunk_ids.add(cid)
                parent_ids.add(pid)
                by_dataset[ds] = by_dataset.get(ds, 0) + 1
            except json.JSONDecodeError as e:
                result["issues"].append(f"JSON error at line {line_no}: {e}")

    result["total_chunks"] = total
    result["unique_chunk_ids"] = len(chunk_ids)
    result["unique_parent_ids"] = len(parent_ids)
    result["by_dataset"] = by_dataset

    # Chunks should be >= source records (chunking can only increase count)
    if total < EXPECTED_TOTAL_RECORDS:
        result["issues"].append(
            f"Total chunks ({total}) < expected source records ({EXPECTED_TOTAL_RECORDS}). "
            "Check if chunking ran correctly."
        )

    return result


def validate_image_manifest(manifest_path: Path) -> dict:
    """Validate the image_manifest.jsonl file, checking each image file exists."""
    result = {
        "path": str(manifest_path),
        "exists": manifest_path.exists(),
        "total_images": 0,
        "images_exist": 0,
        "images_missing": 0,
        "by_dataset": {},
        "issues": [],
    }

    if not manifest_path.exists():
        result["issues"].append(f"File not found: {manifest_path}")
        return result

    missing_samples = []

    with open(manifest_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                result["total_images"] += 1
                ds = item.get("dataset", "unknown")
                result["by_dataset"][ds] = result["by_dataset"].get(ds, 0) + 1

                img_path = item.get("image_path", "")
                if img_path and Path(img_path).exists():
                    result["images_exist"] += 1
                else:
                    result["images_missing"] += 1
                    if len(missing_samples) < 5:
                        missing_samples.append(img_path)
            except json.JSONDecodeError as e:
                result["issues"].append(f"JSON error at line {line_no}: {e}")

    if missing_samples:
        result["issues"].append(
            f"{result['images_missing']} images missing from disk. "
            f"Samples: {missing_samples[:3]}"
        )

    return result


def run_validation() -> dict:
    """Run full output validation and write m1_summary.json."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 60)
    print("M1 Output Validation")
    print("=" * 60)

    corpus_result = validate_unified_corpus(config.UNIFIED_CORPUS_PATH)
    manifest_result = validate_image_manifest(config.IMAGE_MANIFEST_PATH)

    # Print corpus results
    print(f"\n[unified_corpus.jsonl]")
    print(f"  Total chunks         : {corpus_result['total_chunks']}")
    print(f"  Unique parent records: {corpus_result['unique_parent_ids']}")
    print(f"  Expected source recs : {EXPECTED_TOTAL_RECORDS}")
    for ds, cnt in sorted(corpus_result["by_dataset"].items()):
        expected = EXPECTED_SOURCE_RECORDS.get(ds, "?")
        print(f"    {ds:15s}: {cnt} chunks (source: {expected} records)")
    if corpus_result["issues"]:
        for issue in corpus_result["issues"]:
            print(f"  ISSUE: {issue}")

    # Print manifest results
    print(f"\n[image_manifest.jsonl]")
    print(f"  Total images   : {manifest_result['total_images']}")
    print(f"  Images on disk : {manifest_result['images_exist']}")
    print(f"  Images missing : {manifest_result['images_missing']}")
    print(f"  Expected images: {EXPECTED_TOTAL_IMAGES}")
    for ds, cnt in sorted(manifest_result["by_dataset"].items()):
        print(f"    {ds:15s}: {cnt}")
    if manifest_result["issues"]:
        for issue in manifest_result["issues"]:
            print(f"  ISSUE: {issue}")

    # Summary
    all_issues = corpus_result["issues"] + manifest_result["issues"]
    all_ok = len(all_issues) == 0

    summary = {
        "all_ok": all_ok,
        "unified_corpus": corpus_result,
        "image_manifest": manifest_result,
        "expected_source_records": EXPECTED_SOURCE_RECORDS,
        "expected_total_records": EXPECTED_TOTAL_RECORDS,
        "expected_total_images": EXPECTED_TOTAL_IMAGES,
        "total_issues": len(all_issues),
    }

    # Save report
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.REPORTS_DIR / "m1_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Overall: {'ALL PASS' if all_ok else 'ISSUES FOUND'}")
    print(f"Report saved: {report_path}")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    result = run_validation()
    sys.exit(0 if result["all_ok"] else 1)
