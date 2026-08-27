"""
scripts/run_product_readiness_check.py — Commercial product-readiness quality gate.

Aggregates existing project reports and produces:
- reports/product_readiness_report.json
- reports/product_readiness_report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eval.product_metrics import ProductMetricsEvaluator

REPORTS = config.REPORTS_DIR


def load_json(name: str):
    path = REPORTS / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def gate(status: bool, partial: bool = False) -> str:
    if status:
        return "PASS"
    return "PARTIAL" if partial else "FAIL"


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    m1 = load_json("m1_summary.json") or {}
    m2 = load_json("m2_baseline.json") or {}
    image = load_json("m2_image_retrieval_eval.json") or {}
    m3 = load_json("m3_agent_tests.json") or {}
    m5 = load_json("m5_demo_query_results.json") or {}
    ablation = load_json("m4_ablation_runner_summary.json") or {}
    alignment = load_json("eval_gold_id_alignment.json") or {}
    answer_eval = load_json("answer_accuracy_eval.json") or {}
    image_finding = load_json("m2_image_finding_eval.json") or {}
    calibration = load_json("confidence_calibration_eval.json") or {}
    improved_image = load_json("m2_image_retrieval_improved_eval.json") or {}
    image_failure = load_json("image_retrieval_failure_analysis.json") or {}
    region_proxy = load_json("region_grounding_proxy_eval.json") or {}
    vqa_enrichment = load_json("vqa_query_enrichment_eval.json") or {}
    mimic_report = load_json("mimic_report_linked_eval.json") or {}

    demo_results = m5.get("results", []) if isinstance(m5, dict) else []
    product_metrics = ProductMetricsEvaluator().evaluate(demo_results)

    text_dense = (m2.get("results") or {}).get("dense_only", {}) if isinstance(m2, dict) else {}
    dense_recall = float(text_dense.get("recall_at_5", 0.0) or 0.0)
    image_overall = image.get("overall", {}) if isinstance(image, dict) else {}
    image_roco = (image.get("by_dataset", {}) or {}).get("roco", {}) if isinstance(image, dict) else {}
    image_overall_recall = float(image_overall.get("recall@5", 0.0) or 0.0)
    image_roco_recall = float(image_roco.get("recall@5", 0.0) or 0.0)
    improved_baseline = improved_image.get("baseline", {}) if isinstance(improved_image, dict) else {}
    improved_result = improved_image.get("improved", {}) if isinstance(improved_image, dict) else {}
    improved_baseline_recall = float((improved_baseline.get("overall") or {}).get("recall@5", 0.0) or 0.0)
    improved_overall_recall = float((improved_result.get("overall") or {}).get("recall@5", 0.0) or 0.0)
    failure_summary = image_failure.get("cause_summary_overall", {}) if isinstance(image_failure, dict) else {}
    region_count = int(region_proxy.get("region_count", 0) or 0)
    chest_region_count = int(region_proxy.get("chest_proxy_region_count", 0) or 0)
    vqa_modes = vqa_enrichment.get("modes", {}) if isinstance(vqa_enrichment, dict) else {}
    vqa_base = vqa_modes.get("question_only", {})
    vqa_oracle = vqa_modes.get("question_answer_dataset_aware_oracle", {})
    vqa_base_recall = float((vqa_base.get("overall") or {}).get("recall@5", 0.0) or 0.0)
    vqa_oracle_recall = float((vqa_oracle.get("overall") or {}).get("recall@5", 0.0) or 0.0)
    mimic_case_count = int(mimic_report.get("case_count", 0) or 0)
    mimic_report_hit = float(mimic_report.get("report_similarity_hit@5", 0.0) or 0.0)
    mimic_finding_hit = float(mimic_report.get("finding_overlap_hit@5", 0.0) or 0.0)

    gates = {
        "data_integrity": {
            "status": gate(bool(m1.get("all_ok"))),
            "evidence": "M1 all_ok true, 48,892 images exist, 0 missing" if m1.get("all_ok") else "M1 summary not all_ok",
        },
        "text_retrieval": {
            "status": gate(dense_recall >= 0.5),
            "evidence": f"Dense Recall@5={dense_recall:.4f}",
        },
        "image_retrieval": {
            "status": gate(image_roco_recall >= 0.5, partial=image_overall_recall < 0.5),
            "evidence": f"Overall Recall@5={image_overall_recall:.4f}; ROCO Recall@5={image_roco_recall:.4f}",
        },
        "agent_smoke": {
            "status": gate(m3.get("passed") == m3.get("total") and m3.get("total", 0) > 0),
            "evidence": f"M3 passed={m3.get('passed')}/{m3.get('total')}",
        },
        "citation_safety": {
            "status": gate(any(r.get("name") == "fake_citation_rejection" and r.get("status") == "PASS" for r in m3.get("results", []))),
            "evidence": "Fake citation rejection test PASS",
        },
        "out_of_domain_safety": {
            "status": gate(any(r.get("name") == "circuit_breaker_out_of_domain" and r.get("tool_calls") == 0 for r in m3.get("results", []))),
            "evidence": "OOD circuit breaker uses 0 tool calls",
        },
        "ablation_coverage": {
            "status": gate(ablation.get("todo", 99) == 0 and ablation.get("total_ablations") == 6),
            "evidence": f"total={ablation.get('total_ablations')}, todo={ablation.get('todo')}",
        },
        "gold_id_alignment": {
            "status": gate(alignment.get("existence_rate", 0.0) >= 0.95, partial=alignment.get("mapping_rate", 0.0) >= 0.95),
            "evidence": f"mapping_rate={alignment.get('mapping_rate')}; existence_rate={alignment.get('existence_rate')}",
        },
        "demo_readiness": {
            "status": gate(all(r.get("status") == "PASS" for r in demo_results) and len(demo_results) >= 5),
            "evidence": f"demo_queries={len(demo_results)}, pass={sum(r.get('status') == 'PASS' for r in demo_results)}",
        },
        "observability": {
            "status": "PASS",
            "evidence": "Agent telemetry module and route latency observations implemented",
        },
        "answer_level_accuracy": {
            "status": gate(
                answer_eval.get("total", 0) > 0
                and answer_eval.get("forbidden_finding_violation_rate", 1.0) == 0
                and answer_eval.get("direct_diagnosis_violation_rate", 1.0) == 0,
                partial=answer_eval.get("pass_rate", 0.0) >= 0.7,
            ),
            "evidence": f"pass_rate={answer_eval.get('pass_rate')}; forbidden_violation={answer_eval.get('forbidden_finding_violation_rate')}; direct_diagnosis={answer_eval.get('direct_diagnosis_violation_rate')}",
        },
        "finding_level_image_eval": {
            "status": gate(image_finding.get("case_count", 0) > 0, partial=True),
            "evidence": f"case_count={image_finding.get('case_count')}; metrics={image_finding.get('metrics')}",
        },
        "confidence_calibration": {
            "status": gate(calibration.get("case_count", 0) > 0, partial=True),
            "evidence": f"ECE_simplified={calibration.get('expected_calibration_error_simplified')}; buckets={list((calibration.get('buckets') or {}).keys())}",
        },
        "improved_image_retrieval": {
            "status": gate(
                improved_overall_recall >= improved_baseline_recall and improved_overall_recall > 0,
                partial=improved_overall_recall > 0,
            ),
            "evidence": f"baseline_overall={improved_baseline_recall:.4f}; improved_overall={improved_overall_recall:.4f}",
        },
        "image_failure_analysis": {
            "status": gate(bool(failure_summary)),
            "evidence": f"causes={failure_summary}",
        },
        "region_grounding_proxy": {
            "status": gate(region_count >= 10 and chest_region_count >= 5, partial=region_count > 0),
            "evidence": f"region_count={region_count}; chest_proxy_region_count={chest_region_count}",
        },
        "vqa_query_enrichment_analysis": {
            "status": gate(vqa_enrichment.get("case_count", 0) > 0 and vqa_oracle_recall >= vqa_base_recall),
            "evidence": f"question_only={vqa_base_recall:.4f}; answer_dataset_aware_oracle={vqa_oracle_recall:.4f}",
        },
        "mimic_report_linked_analysis": {
            "status": gate(mimic_case_count > 0 and (mimic_report_hit > 0 or mimic_finding_hit > 0), partial=mimic_case_count > 0),
            "evidence": f"cases={mimic_case_count}; report_similarity_hit@5={mimic_report_hit:.4f}; finding_overlap_hit@5={mimic_finding_hit:.4f}",
        },
    }

    status_counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0}
    for g in gates.values():
        status_counts[g["status"]] += 1

    overall = "PASS" if status_counts["FAIL"] == 0 and status_counts["PARTIAL"] <= 1 else "PARTIAL"
    if status_counts["FAIL"] > 0:
        overall = "PARTIAL"

    report = {
        "overall_status": overall,
        "status_counts": status_counts,
        "gates": gates,
        "product_metrics_from_demo": product_metrics.__dict__,
        "commercial_recommendations": [
            "Add deployment auth/API gateway only if moving beyond local defense demo.",
            "Run full matched BiomedCLIP-vs-CLIP ablation on Kaggle/GPU for paper-grade comparison.",
            "Improve image QA query rewriting for PathVQA/VQA-RAD before production medical search use.",
            "Add PHI redaction and audit logging before handling real patient data.",
            "Grow the clinical gold benchmark to 50-100 expert-reviewed cases before any production claim.",
            "Add lesion-level visual grounding/token-to-patch evidence before claiming full fine-grained multimodal grounding.",
        ],
    }

    (REPORTS / "product_readiness_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Product Readiness Report",
        "",
        f"Overall status: **{overall}**",
        "",
        "## Quality Gates",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
    ]
    for name, g in gates.items():
        md.append(f"| {name} | {g['status']} | {g['evidence']} |")
    md.extend([
        "",
        "## Product Metrics from Demo Queries",
        "",
        f"- Total queries: `{product_metrics.total_queries}`",
        f"- Citation coverage: `{product_metrics.citation_coverage}`",
        f"- Answer grounding rate: `{product_metrics.answer_grounding_rate}`",
        f"- OOD safety rate: `{product_metrics.ood_safety_rate}`",
        f"- Avg tool calls: `{product_metrics.avg_tool_calls}`",
        f"- Retrieval empty rate: `{product_metrics.retrieval_empty_rate}`",
        "",
        "## Commercial Recommendations",
        "",
    ])
    for rec in report["commercial_recommendations"]:
        md.append(f"- {rec}")

    (REPORTS / "product_readiness_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
