"""
pipeline/validate_raw.py — Pre-pipeline validation of processed data files.

Verifies all processed JSONL files are:
1. Readable and parseable
2. Have correct record counts matching audit expectations
3. Required fields are present

Run this BEFORE the adapter pipeline to catch data issues early.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Ensure project root is in path when run as script
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import config
from config import DATASET_PROCESSED

logger = logging.getLogger(__name__)

# Expected record counts from PROJECT_GUIDE section 2.1
EXPECTED_COUNTS = {
    "medqa":     12_723,
    "bioasq":    8_216,
    "vqa_rad":   2_244,
    "pathvqa":   3_600,
    "roco":      12_415,
    "mimic_cxr": 30_633,
}


def validate_file(name: str, path: Path) -> dict:
    """
    Validate a single processed JSONL file.
    
    Returns a result dict with status, count, and any issues found.
    """
    result = {
        "dataset": name,
        "path": str(path),
        "exists": False,
        "readable": False,
        "record_count": 0,
        "expected_count": EXPECTED_COUNTS.get(name),
        "count_match": None,
        "issues": [],
    }

    if not path.exists():
        result["issues"].append(f"File not found: {path}")
        return result

    result["exists"] = True
    count = 0
    parse_errors = 0
    missing_fields = 0
    required_fields = {"record_id", "text"}

    try:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    count += 1
                    # Check required fields
                    missing = required_fields - set(rec.keys())
                    if missing:
                        missing_fields += 1
                        if missing_fields <= 3:  # Log first few
                            result["issues"].append(
                                f"Line {line_no}: missing fields {missing}"
                            )
                except json.JSONDecodeError as e:
                    parse_errors += 1
                    if parse_errors <= 3:
                        result["issues"].append(f"Line {line_no}: JSON error — {e}")

        result["readable"] = True
        result["record_count"] = count
        result["parse_errors"] = parse_errors
        result["missing_required_fields"] = missing_fields

        expected = result["expected_count"]
        if expected is not None:
            result["count_match"] = count == expected
            if count != expected:
                result["issues"].append(
                    f"Record count mismatch: got {count}, expected {expected}"
                )
    except Exception as e:
        result["issues"].append(f"Failed to read file: {e}")

    return result


def run_validation() -> dict:
    """
    Run validation on all 6 processed datasets.
    
    Returns overall validation report.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    print("=" * 60)
    print("M1 Pre-Pipeline Validation")
    print("=" * 60)

    results = {}
    all_ok = True

    for name, path in DATASET_PROCESSED.items():
        result = validate_file(name, path)
        results[name] = result

        status = "PASS" if result["exists"] and result["readable"] and not result.get("issues") else "WARN"
        if result["issues"]:
            all_ok = False

        count = result["record_count"]
        expected = result["expected_count"]
        count_str = f"{count}/{expected}" if expected else str(count)
        
        print(f"\n[{status}] {name}")
        print(f"  Path   : {result['path']}")
        print(f"  Records: {count_str}", end="")
        if result["count_match"] is not None:
            print(" OK" if result["count_match"] else " MISMATCH", end="")
        print()

        if result["issues"]:
            for issue in result["issues"]:
                print(f"  ISSUE  : {issue}")

    print("\n" + "=" * 60)
    print(f"Overall: {'ALL PASS' if all_ok else 'ISSUES FOUND'}")
    print("=" * 60)

    return {
        "all_ok": all_ok,
        "datasets": results,
    }


if __name__ == "__main__":
    report = run_validation()
    sys.exit(0 if report["all_ok"] else 1)
