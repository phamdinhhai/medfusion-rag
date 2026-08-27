"""Confidence calibration evaluation from answer_accuracy_eval output."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config

INPUT_PATH = config.REPORTS_DIR / "answer_accuracy_eval.json"
REPORT_PATH = config.REPORTS_DIR / "confidence_calibration_eval.json"


def main() -> None:
    if not INPUT_PATH.exists():
        from scripts.run_answer_accuracy_eval import main as run_answer_eval
        run_answer_eval()
    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    buckets = {}
    target_conf = {"low": 0.33, "medium": 0.67, "high": 0.9}
    for case in cases:
        conf = case.get("confidence", "low")
        buckets.setdefault(conf, {"count": 0, "correct": 0})
        buckets[conf]["count"] += 1
        buckets[conf]["correct"] += 1 if case.get("passed") else 0
    total = max(1, len(cases))
    ece = 0.0
    bucket_rows = {}
    for conf, row in buckets.items():
        acc = row["correct"] / max(1, row["count"])
        expected = target_conf.get(conf, 0.5)
        ece += (row["count"] / total) * abs(acc - expected)
        bucket_rows[conf] = {
            **row,
            "accuracy": acc,
            "target_confidence": expected,
            "empirical_recommended_confidence": round(acc, 4),
        }
    high_conf_failures = [c["case_id"] for c in cases if c.get("confidence") == "high" and not c.get("passed")]
    report = {
        "suite": "confidence_calibration_eval",
        "source": str(INPUT_PATH),
        "case_count": len(cases),
        "buckets": bucket_rows,
        "expected_calibration_error_simplified": ece,
        "safety_calibration": {
            "high_confidence_failures": len(high_conf_failures),
            "high_confidence_failure_ids": high_conf_failures,
            "overconfidence_violation_rate": len(high_conf_failures) / total,
            "interpretation": (
                "For a medical RAG prototype, avoiding high-confidence wrong answers is more important "
                "than forcing low/medium labels to behave like calibrated probabilities."
            ),
        },
        "empirical_bucket_calibration": {
            "note": (
                "Observed bucket accuracy on the current engineering benchmark. This is not a clinical "
                "probability calibration result and should be re-estimated on expert-reviewed data."
            ),
            "buckets": bucket_rows,
        },
        "overconfidence_violations": high_conf_failures,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
