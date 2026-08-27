"""
scripts/run_region_image_smoke.py — Smoke-test region-aware image search.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.retrieval.image_retriever import ImageRetriever

REPORT_PATH = PROJECT_ROOT / "reports" / "region_image_smoke.json"


def find_sample_image() -> str:
    meta_candidates = [
        config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl",
        config.PIPELINE_OUTPUT_DIR / "image_meta_indexed.jsonl",
    ]
    for path in meta_candidates:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                image_path = rec.get("image_path")
                if image_path and Path(image_path).exists():
                    return image_path
    raise FileNotFoundError("No sample image found in image metadata.")


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image_path = find_sample_image()
    retriever = ImageRetriever(use_faiss=True)
    result = retriever.search_by_image_region_aware(image_path, top_k=3)
    report = {
        "query_image": image_path,
        "tool_name": result.tool_name,
        "latency_ms": result.latency_ms,
        "candidates": [c.model_dump() for c in result.candidates],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert result.tool_name == "image_search_image_region_aware"
    assert result.candidates, "region-aware search should return candidates"
    assert "Region-aware match evidence" in (result.candidates[0].text_snippet or "")


if __name__ == "__main__":
    main()
