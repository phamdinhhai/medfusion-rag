"""Targeted regression checks for code-level Medical RAG upgrades.

These tests are deterministic and lightweight. They focus on guardrail behavior
introduced after defense-risk review: Vietnamese synonym handling, negated
evidence scoring, generic X-ray anatomy safety, and image/report-linked fallback
route logging.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_loop import AgentLoop
from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.retrieval.image_retriever import ImageRetriever
from src.schema import CandidateItem, ToolResult

REPORT_PATH = PROJECT_ROOT / "reports" / "code_upgrade_regression.json"


class FakeImageRetriever:
    def search_by_image_with_query(self, image_path: str, query: str, top_k: int = 5) -> ToolResult:
        return ToolResult(
            tool_name="fake_image_search",
            candidates=[
                CandidateItem(
                    global_id="mimic_cxr:main:main-1",
                    dataset="mimic_cxr",
                    score=0.80,
                    text_snippet="Chest radiograph with possible pleural effusion.",
                    image_path=image_path,
                )
            ],
            latency_ms=1.0,
        )


class FakeTextRetriever:
    def get_by_global_id(self, global_id: str):
        return CandidateItem(
            global_id=global_id,
            dataset="mimic_cxr",
            score=0.75,
            text_snippet="Moderate pleural effusion is present on the linked report.",
        )

    def search(self, query: str, top_k: int = 5) -> ToolResult:
        return ToolResult(
            tool_name="fake_text_search",
            candidates=[
                CandidateItem(
                    global_id="mimic_cxr:main:main-2",
                    dataset="mimic_cxr",
                    score=0.70,
                    text_snippet="Report impression: pleural effusion is present.",
                )
            ],
            latency_ms=1.0,
        )


def check(name: str, passed: bool, details: str) -> dict:
    return {"name": name, "passed": bool(passed), "details": details}


def test_vietnamese_synonyms() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("Ảnh phổi này có tràn khí màng phổi không?", "both")
    passed = profile.anatomy == "chest" and "pneumothorax" in profile.requested_findings
    return check(
        "vietnamese_pneumothorax_synonym_detected",
        passed,
        f"anatomy={profile.anatomy} findings={sorted(profile.requested_findings)}",
    )


def test_negated_requested_finding_penalty() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    positive = CandidateItem(
        global_id="mimic_cxr:main:main-positive",
        dataset="mimic_cxr",
        score=0.50,
        text_snippet="There is a small right pneumothorax on the chest radiograph.",
    )
    negated = CandidateItem(
        global_id="mimic_cxr:main:main-negated",
        dataset="mimic_cxr",
        score=0.55,
        text_snippet="No pneumothorax is identified. The lungs are clear.",
    )
    result = analyzer.rerank_and_filter("Does this chest x-ray show pneumothorax?", [negated, positive], "both", top_k=2)
    ordered_ids = [c.global_id for c in result.candidates]
    passed = ordered_ids[0] == positive.global_id and any(
        "negated_requested_finding_evidence" in warning for warning in result.warnings
    )
    return check(
        "negated_requested_finding_is_not_boosted",
        passed,
        f"ordered={ordered_ids} warnings={result.warnings} summary={result.summary}",
    )


def test_image_retriever_vietnamese_terms() -> dict:
    terms = ImageRetriever._query_terms("X-quang ngực có tràn dịch màng phổi và tim to không?")
    expected = {"x-quang", "ngực", "tràn dịch màng phổi", "tim to"}
    return check(
        "image_retriever_extracts_vietnamese_terms",
        expected.issubset(terms),
        f"terms={sorted(terms)}",
    )


def test_generic_xray_not_forced_to_chest() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("Ảnh X-quang này có vấn đề gì?", "both")
    passed = profile.anatomy == "unknown" and profile.is_personal_image_query
    return check(
        "generic_xray_anatomy_remains_unknown",
        passed,
        f"anatomy={profile.anatomy} personal={profile.is_personal_image_query}",
    )


def test_report_linked_fallback_route_log() -> dict:
    agent = AgentLoop(text_retriever=FakeTextRetriever(), image_retriever=FakeImageRetriever())
    answer = agent.run("Ảnh phổi này có tràn dịch màng phổi không?", image_path="fake.png")
    joined = "\n".join(answer.route_log)
    passed = "REPORT_LINKED_FALLBACK" in joined and "ACTION text_search_multihop" in joined
    return check(
        "image_query_uses_report_linked_fallback",
        passed,
        joined,
    )


def test_vqa_question_similarity() -> dict:
    sim = ImageRetriever._vqa_question_similarity(
        "what is present?",
        "what is present? � lymphocytes",
    )
    mismatch = ImageRetriever._vqa_question_similarity(
        "what is present?",
        "is the liver cirrhotic? � yes",
    )
    passed = sim >= 0.99 and mismatch < 0.4
    return check(
        "vqa_question_prefix_similarity_detected",
        passed,
        f"sim={sim:.4f} mismatch={mismatch:.4f}",
    )


def test_vqa_question_match_rerank_boost() -> dict:
    retriever = ImageRetriever(use_faiss=False)
    matched = CandidateItem(
        global_id="pathvqa:validation:pathvqa-validation-1",
        dataset="pathvqa",
        score=0.40,
        text_snippet="what is present? � inflammatory cells",
    )
    unmatched = CandidateItem(
        global_id="pathvqa:validation:pathvqa-validation-2",
        dataset="pathvqa",
        score=0.45,
        text_snippet="is the liver cirrhotic? � yes",
    )
    ranked = retriever._rerank_text_to_image("what is present?", [unmatched, matched], top_k=2)
    ordered = [c.global_id for c in ranked]
    passed = ordered[0] == matched.global_id
    return check(
        "vqa_question_match_boosts_candidate",
        passed,
        f"ordered={ordered} scores={[round(c.score, 4) for c in ranked]}",
    )


def test_source_hint_inference_explicit_context() -> dict:
    cases = {
        "VQA-RAD ventricles question": "vqa_rad",
        "histopathology microscopy image": "pathvqa",
        "portable chest radiograph report": "mimic_cxr",
        "ROCO caption retrieval": "roco",
    }
    observed = {q: AgentLoop._infer_image_dataset_hint(q) for q in cases}
    passed = all(observed[q] == expected for q, expected in cases.items())
    return check(
        "explicit_source_hint_inference",
        passed,
        f"observed={observed}",
    )


def test_source_hint_generic_image_not_forced() -> dict:
    queries = [
        "what is shown in this image?",
        "Ảnh X-quang này có vấn đề gì?",
        "is there any abnormality?",
    ]
    observed = {q: AgentLoop._infer_image_dataset_hint(q) for q in queries}
    passed = all(value is None for value in observed.values())
    return check(
        "generic_image_query_not_forced_to_dataset",
        passed,
        f"observed={observed}",
    )


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tests = [
        test_vietnamese_synonyms(),
        test_negated_requested_finding_penalty(),
        test_image_retriever_vietnamese_terms(),
        test_generic_xray_not_forced_to_chest(),
        test_report_linked_fallback_route_log(),
        test_vqa_question_similarity(),
        test_vqa_question_match_rerank_boost(),
        test_source_hint_inference_explicit_context(),
        test_source_hint_generic_image_not_forced(),
    ]
    summary = {
        "suite": "code_upgrade_regression",
        "total": len(tests),
        "passed": sum(1 for t in tests if t["passed"]),
        "failed": sum(1 for t in tests if not t["passed"]),
        "tests": tests,
    }
    REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
