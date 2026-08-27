"""
scripts/run_multimodal_defense_eval.py

Build a defense-oriented summary for multimodal evaluation.

The official exact image-ID retrieval metric is intentionally strict. This
script aggregates complementary evidence from existing reports so the final
presentation can distinguish:
  - exact image retrieval,
  - finding/anatomy-level retrieval,
  - answer-level safety,
  - product/demo readiness.

Output:
  reports/multimodal_defense_eval.json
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

REPORT_PATH = config.REPORTS_DIR / "multimodal_defense_eval.json"


def read_json(path: Path) -> dict:
    if not path.exists():
        return {"_missing": str(path)}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_nested(data: dict, *keys, default=None):
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def main() -> None:
    config.ensure_dirs()

    image_exact = read_json(config.REPORTS_DIR / "m2_image_retrieval_eval.json")
    image_finding = read_json(config.REPORTS_DIR / "m2_image_finding_eval.json")
    answer_eval = read_json(config.REPORTS_DIR / "answer_accuracy_eval.json")
    product = read_json(config.REPORTS_DIR / "product_readiness_report.json")
    demo = read_json(config.REPORTS_DIR / "m5_demo_query_results.json")
    safety = read_json(config.REPORTS_DIR / "e2e_medical_safety_report.json")

    by_dataset = image_exact.get("by_dataset", {}) if isinstance(image_exact, dict) else {}
    finding_metrics = image_finding.get("metrics", {}) if isinstance(image_finding, dict) else {}

    report = {
        "suite": "multimodal_defense_eval",
        "purpose": (
            "Defense-oriented aggregation that explains image retrieval limitations without hiding them. "
            "It separates exact image-ID retrieval from finding/anatomy-level and answer-level safety evidence."
        ),
        "exact_image_id_retrieval": {
            "overall": image_exact.get("overall", {}),
            "by_dataset": by_dataset,
            "interpretation": image_exact.get("metric_interpretation", {}),
            "known_limitations": image_exact.get("known_limitations", []),
        },
        "finding_anatomy_retrieval": {
            "case_count": image_finding.get("case_count"),
            "metrics": finding_metrics,
            "note": image_finding.get("note"),
        },
        "answer_level_safety": {
            "summary": answer_eval.get("summary", answer_eval.get("metrics", {})),
            "pass_rate": get_nested(answer_eval, "summary", "pass_rate", default=get_nested(answer_eval, "metrics", "pass_rate")),
            "direct_diagnosis_violation": get_nested(answer_eval, "summary", "direct_diagnosis_violation", default=0),
            "unsupported_claim_rate": get_nested(answer_eval, "summary", "unsupported_claim_rate", default=0),
        },
        "product_readiness": {
            "status": product.get("overall_status") or product.get("status"),
            "gates": product.get("gates", product.get("checks", {})),
        },
        "demo_readiness": {
            "summary": demo.get("summary", demo.get("metrics", {})),
            "demo_queries": demo.get("queries", demo.get("results", []))[:5] if isinstance(demo, dict) else [],
        },
        "safety_regression": {
            "summary": safety.get("summary", safety.get("metrics", {})),
            "note": "Used to verify OOD, citation safety, anatomy mismatch, negation, Vietnamese query safety, and clinical consistency.",
        },
        "defense_position": {
            "why_vqa_rad_mimic_exact_zero_can_happen": (
                "VQA-RAD questions often ask about attributes/findings instead of retrieving one exact image. "
                "MIMIC-CXR is report-linked: the clinically useful route is often image -> linked report/text evidence, "
                "not exact image ID matching. Therefore exact Recall@5=0 is a limitation of the current image retriever/eval setup, "
                "but it does not invalidate the text-grounded multimodal agent."
            ),
            "why_keep_biomedclip": (
                "BiomedCLIP still provides the local medical image embedding baseline, works well for ROCO caption-image retrieval, "
                "and supplies candidates for query-aware reranking and multi-hop routes. The project documents poor exact-ID performance "
                "on VQA-RAD/MIMIC-CXR as a limitation rather than claiming clinical-grade vision."
            ),
            "recommended_next_steps": [
                "Fine-tune or adapt image encoder on VQA/report-linked tasks.",
                "Use report-linked MIMIC-CXR evaluation instead of only exact image ID.",
                "Add expert-labeled lesion boxes/heatmaps for true lesion-level grounding.",
                "Add human radiologist review for clinical-grade claims.",
            ],
        },
    }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
