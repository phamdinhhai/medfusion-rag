"""Run the final lightweight validation suite before demo/defense.

This script intentionally avoids rebuilding indexes. It runs only evaluators that
consume existing artifacts and regression-test deterministic guardrails.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "final_validation_summary.json"

COMMANDS = [
    [sys.executable, "scripts/run_e2e_medical_safety_tests.py"],
    [sys.executable, "scripts/run_code_upgrade_regression.py"],
    [sys.executable, "scripts/run_answer_accuracy_eval.py"],
    [sys.executable, "scripts/run_confidence_calibration_eval.py"],
    [sys.executable, "scripts/run_m2_image_retrieval_improved_eval.py"],
    [sys.executable, "scripts/analyze_image_retrieval_failures.py"],
    [sys.executable, "scripts/run_region_grounding_proxy_eval.py"],
    [sys.executable, "scripts/run_vqa_query_enrichment_eval.py"],
    [sys.executable, "scripts/run_mimic_report_linked_eval.py"],
    [sys.executable, "scripts/run_product_readiness_check.py"],
]


def run_command(cmd: list[str]) -> dict:
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    return {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = [run_command(cmd) for cmd in COMMANDS]
    summary = {
        "suite": "final_validation",
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
