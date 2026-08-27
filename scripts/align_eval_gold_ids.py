"""
scripts/align_eval_gold_ids.py — Normalize legacy eval gold IDs.

Reads eval_data/eval_cases_v2_full.json, adds canonical ID fields without
destroying original IDs, and writes:
- eval_data/eval_cases_v2_aligned.json
- reports/eval_gold_id_alignment.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eval.id_mapping import (
    build_corpus_id_set,
    build_image_id_lookup,
    mapping_coverage_report,
    normalize_gold_id,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    src_path = config.EVAL_DATA_DIR / "eval_cases_v2_full.json"
    out_path = config.EVAL_DATA_DIR / "eval_cases_v2_aligned.json"
    report_path = config.REPORTS_DIR / "eval_gold_id_alignment.json"

    if not src_path.exists():
        raise FileNotFoundError(f"Eval file not found: {src_path}")

    with open(src_path, encoding="utf-8") as f:
        cases = json.load(f)

    corpus_ids = build_corpus_id_set(config.UNIFIED_CORPUS_PATH)
    image_lookup = build_image_id_lookup(config.IMAGE_MANIFEST_PATH)
    comparable_ids = set(corpus_ids) | set(image_lookup.values())
    aligned = []
    for case in cases:
        c = dict(case)
        raw_text = c.get("gold_text_id")
        if raw_text:
            canonical = normalize_gold_id(raw_text)
            c.setdefault("gold_text_id_raw", raw_text)
            c["gold_text_id_canonical"] = canonical
            c["gold_id_alignment_status"] = "exists" if canonical in corpus_ids else "mapped_missing"
            # Keep old gold_text_id for backward compatibility, but add explicit normalized field.
        raw_image = c.get("gold_image_id")
        if raw_image:
            canonical_img = image_lookup.get(raw_image) or normalize_gold_id(raw_image)
            c.setdefault("gold_image_id_raw", raw_image)
            c["gold_image_id_canonical"] = canonical_img
            c["gold_image_alignment_status"] = "exists" if canonical_img in comparable_ids else "mapped_missing"
        aligned.append(c)

    coverage = mapping_coverage_report(aligned, comparable_ids)
    coverage.update({
        "source_eval_file": str(src_path),
        "output_eval_file": str(out_path),
        "corpus_path": str(config.UNIFIED_CORPUS_PATH),
        "total_eval_cases": len(aligned),
    })

    out_path.write_text(json.dumps(aligned, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(coverage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
