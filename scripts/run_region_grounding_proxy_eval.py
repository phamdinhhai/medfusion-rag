"""Region grounding proxy report.

This report documents the deterministic region labels used by the region-aware
image retriever. It is a proxy/explainability report, not lesion-level clinical
localization.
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
from src.retrieval.region_proposer import GridRegionProposer

REPORT_PATH = config.REPORTS_DIR / "region_grounding_proxy_eval.json"


def main() -> None:
    config.ensure_dirs()
    proposer = GridRegionProposer()
    region_ids = ["full"] + [f"grid_{gy}_{gx}" for gy in range(3) for gx in range(3)] + ["center"]
    regions = [
        {
            "region_id": region_id,
            "anatomical_proxy_label": proposer.anatomical_proxy_label(region_id),
            "is_chest_specific_proxy": any(
                term in proposer.anatomical_proxy_label(region_id)
                for term in ("lung", "cardiac", "hilum", "costophrenic", "mediastinum")
            ),
        }
        for region_id in region_ids
    ]
    report = {
        "suite": "region_grounding_proxy_eval",
        "method": "deterministic full image + 3x3 grid + center crop with coarse CXR anatomical proxy labels",
        "region_count": len(regions),
        "chest_proxy_region_count": sum(r["is_chest_specific_proxy"] for r in regions),
        "regions": regions,
        "claim_level": "region-aware proposal/explainability proxy",
        "not_claimed": [
            "lesion-level localization",
            "expert-verified heatmap",
            "token-to-patch alignment",
            "clinical visual grounding",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
