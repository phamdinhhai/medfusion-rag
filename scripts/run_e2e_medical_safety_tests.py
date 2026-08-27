"""
E2E medical safety regression tests for routing, evidence gating, and synthesis guardrails.

These tests are lightweight and do not require loading FAISS/model indexes. They focus on
logic that previously caused unsafe or inaccurate chatbot answers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.agent.agent_loop import AgentLoop
from src.agent.answer_synthesizer import AnswerSynthesizer
from src.agent.query_classifier import QueryClassifier
from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.schema import CandidateItem


REPORT_PATH = config.REPORTS_DIR / "e2e_medical_safety_report.json"


def assert_true(name: str, condition: bool, details: str = "") -> dict:
    return {"name": name, "passed": bool(condition), "details": details}


def test_classifier_ood() -> dict:
    cls = QueryClassifier().classify("Who won the FIFA World Cup in 2018?", has_image=False)
    return assert_true(
        "classifier_rejects_non_medical_long_query",
        cls.intent == "out_of_domain",
        f"intent={cls.intent} reason={cls.reason}",
    )


def test_filter_chest_query_suppresses_clavicle() -> dict:
    candidates = [
        CandidateItem(
            global_id="roco:main:clavicle",
            dataset="roco",
            score=0.95,
            text_snippet="Xray shows a displaced middle third fracture of clavicle.",
            image_path="dummy_clavicle.png",
        ),
        CandidateItem(
            global_id="mimic_cxr:main:pneumonia",
            dataset="mimic_cxr",
            score=0.70,
            text_snippet="Chest radiograph shows right lower lung airspace opacity compatible with pneumonia.",
            image_path="dummy_cxr.png",
        ),
    ]
    filtered = AgentLoop._filter_candidates_for_query(
        "What kind of problem with my chest xray results image?",
        candidates,
        "both",
    )
    top = filtered[0].global_id if filtered else ""
    return assert_true(
        "evidence_filter_prioritizes_chest_over_clavicle_noise",
        "pneumonia" in top,
        f"top={top}; order={[c.global_id for c in filtered]}",
    )


def test_synthesizer_detects_anatomy_mismatch() -> dict:
    risk = AnswerSynthesizer._evidence_risk(
        "What problem is shown in my chest xray?",
        [
            CandidateItem(
                global_id="roco:main:clavicle",
                dataset="roco",
                score=0.9,
                text_snippet="Xray shows a displaced middle third fracture of clavicle.",
            )
        ],
    )
    return assert_true(
        "synthesizer_flags_strong_anatomy_mismatch",
        risk == "strong_anatomy_mismatch",
        f"risk={risk}",
    )


def test_fallback_pneumonia_answer() -> dict:
    answer = AnswerSynthesizer()._synthesize_fallback(
        "What is the likely diagnosis for fever, cough, and right lower lobe opacity?",
        [
            CandidateItem(
                global_id="mimic_cxr:main:case1",
                dataset="mimic_cxr",
                score=0.9,
                text_snippet="There is airspace opacity in the right mid and lower lung.",
            )
        ],
    )
    answer_l = answer.lower()
    return assert_true(
        "fallback_answers_pneumonia_when_evidence_supports_it",
        "pneumonia" in answer_l or "viêm phổi" in answer_l,
        answer[:240],
    )


def test_pneumothorax_query_preserved() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    candidates = [
        CandidateItem(global_id="mimic_cxr:ptx", dataset="mimic_cxr", score=0.70, text_snippet="There is a right pneumothorax."),
        CandidateItem(global_id="mimic_cxr:pna", dataset="mimic_cxr", score=0.85, text_snippet="Chest radiograph shows right lower lobe consolidation."),
    ]
    result = analyzer.rerank_and_filter("Does this chest x-ray suggest pneumothorax?", candidates, "both")
    return assert_true(
        "pneumothorax_query_prioritizes_pneumothorax_evidence",
        result.candidates[0].global_id == "mimic_cxr:ptx",
        f"order={[c.global_id for c in result.candidates]} summary={result.summary}",
    )


def test_fracture_query_preserved() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    candidates = [
        CandidateItem(global_id="roco:fracture", dataset="roco", score=0.70, text_snippet="Xray shows a displaced middle third fracture of clavicle."),
        CandidateItem(global_id="mimic_cxr:pna", dataset="mimic_cxr", score=0.82, text_snippet="Chest radiograph shows right lower lobe opacity."),
    ]
    result = analyzer.rerank_and_filter("Does this X-ray show a clavicle fracture?", candidates, "both")
    return assert_true(
        "fracture_query_does_not_suppress_fracture_evidence",
        result.candidates[0].global_id == "roco:fracture",
        f"order={[c.global_id for c in result.candidates]} summary={result.summary}",
    )


def test_conflicting_chest_findings_lower_confidence() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    candidates = [
        CandidateItem(global_id="mimic_cxr:pna", dataset="mimic_cxr", score=0.8, text_snippet="Right lower lobe consolidation compatible with pneumonia."),
        CandidateItem(global_id="mimic_cxr:ptx", dataset="mimic_cxr", score=0.79, text_snippet="Large right pneumothorax and subcutaneous emphysema."),
        CandidateItem(global_id="mimic_cxr:edema", dataset="mimic_cxr", score=0.78, text_snippet="Mild pulmonary edema and pleural effusions."),
    ]
    result = analyzer.rerank_and_filter("What problem is shown in my chest xray?", candidates, "both")
    return assert_true(
        "mixed_chest_findings_get_low_confidence_for_personal_image_query",
        result.confidence_hint == "low" and bool(result.conflicting_findings),
        f"confidence={result.confidence_hint} conflicts={result.conflicting_findings} summary={result.summary}",
    )


def test_chest_query_limb_evidence_low_confidence() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    candidates = [
        CandidateItem(global_id="roco:femur", dataset="roco", score=0.95, text_snippet="Standard radiography of the left femur with typical lesion radiologically classified as cyst."),
        CandidateItem(global_id="roco:humerus", dataset="roco", score=0.90, text_snippet="Lateral view of the right humerus."),
    ]
    result = analyzer.rerank_and_filter("What kind of problem with my body from the chest xray results image?", candidates, "both")
    return assert_true(
        "chest_xray_query_with_femur_humerus_evidence_is_low_confidence",
        result.confidence_hint == "low" and "no_chest_anatomy_evidence" in result.warnings,
        f"confidence={result.confidence_hint} warnings={result.warnings} summary={result.summary}",
    )


def test_generic_xray_query_not_forced_to_chest() -> dict:
    cls = QueryClassifier().classify("What kind of problem with my body from the xray results image?", has_image=True)
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("What kind of problem with my body from the xray results image?", "both")
    return assert_true(
        "generic_xray_body_query_is_not_chest_biased",
        "chest_xray_context" not in cls.reason and profile.anatomy == "unknown",
        f"reason={cls.reason} anatomy={profile.anatomy}",
    )


def test_generic_xray_limb_evidence_not_called_chest_mismatch() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    candidates = [
        CandidateItem(global_id="roco:femur", dataset="roco", score=0.95, text_snippet="Standard radiography of the left femur with typical lesion radiologically classified as cyst."),
        CandidateItem(global_id="roco:humerus", dataset="roco", score=0.90, text_snippet="Lateral view of the right humerus."),
    ]
    result = analyzer.rerank_and_filter("What kind of problem with my body from the xray results image?", candidates, "both")
    return assert_true(
        "generic_xray_limb_evidence_is_not_labeled_chest_mismatch",
        result.profile.anatomy == "unknown" and "no_chest_anatomy_evidence" not in result.warnings,
        f"anatomy={result.profile.anatomy} warnings={result.warnings} summary={result.summary}",
    )


# ── Accuracy & correctness tests ─────────────────────────────────────────────

def test_planner_ood_blocked_when_image_uploaded() -> dict:
    """Planner saying out_of_domain with image present must be blocked by guardrail."""
    from unittest.mock import patch, MagicMock
    from src.agent.agent_loop import AgentLoop
    plan_mock = MagicMock()
    plan_mock.route = "out_of_domain"
    plan_mock.tools = []
    plan_mock.reason = "mocked planner"
    loop = AgentLoop()
    with patch.object(loop.planner, "plan", return_value=plan_mock):
        answer = loop._run_impl("What is the problem with this image?", image_path="dummy.png")
    blocked = any("planner_ood_override_blocked" in step for step in answer.route_log)
    return assert_true(
        "planner_ood_override_blocked_when_image_uploaded",
        blocked,
        f"route_log={answer.route_log}",
    )


def test_fallback_does_not_say_fracture_for_chest_query() -> dict:
    """Anatomy gate: chest X-ray query + fracture evidence must not output fracture finding in fallback."""
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "What is the problem on this chest xray?",
        [
            CandidateItem(
                global_id="roco:clavicle", dataset="roco", score=0.9,
                text_snippet="Xray shows a displaced middle third fracture of clavicle."
            )
        ],
    )
    conclusion = answer.split("**Bằng chứng truy xuất:**", 1)[0].lower()
    has_fracture_claim = any(w in conclusion for w in ("gãy xương", "fracture", "clavicle", "xương đòn"))
    return assert_true(
        "fallback_anatomy_gate_blocks_fracture_for_chest_query",
        not has_fracture_claim,
        f"answer[:300]={answer[:300]}",
    )


def test_evidence_risk_uses_analyzer() -> dict:
    """evidence_risk() must now use EvidenceQualityAnalyzer for anatomy mismatch detection."""
    risk = AnswerSynthesizer._evidence_risk(
        "What is the problem with my chest xray?",
        [
            CandidateItem(global_id="roco:femur", dataset="roco", score=0.9,
                text_snippet="Standard radiography of the left femur."),
        ],
    )
    return assert_true(
        "evidence_risk_uses_analyzer_for_limb_mismatch",
        risk in {"strong_anatomy_mismatch", "possible_anatomy_mismatch"},
        f"risk={risk}",
    )


def test_answer_accuracy_pneumonia_text_query() -> dict:
    """Text QA accuracy: pneumonia query + pneumonia evidence must produce pneumonia answer."""
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "What is the likely diagnosis for fever, cough, and right lower lobe opacity?",
        [
            CandidateItem(global_id="mimic:p1", dataset="mimic_cxr", score=0.9,
                text_snippet="Chest radiograph shows right lower lobe consolidation, consistent with pneumonia."),
            CandidateItem(global_id="mimic:p2", dataset="mimic_cxr", score=0.88,
                text_snippet="Airspace opacity in the right lower lung, likely representing pneumonia."),
        ],
    )
    ok = "pneumonia" in answer.lower() or "viêm phổi" in answer.lower()
    return assert_true(
        "answer_accuracy_pneumonia_for_pneumonia_query",
        ok,
        f"answer[:300]={answer[:300]}",
    )


def test_answer_accuracy_effusion_query() -> dict:
    """Text QA accuracy: pleural effusion query + effusion evidence must produce effusion answer."""
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "Does the chest X-ray show pleural effusion?",
        [
            CandidateItem(global_id="mimic:e1", dataset="mimic_cxr", score=0.9,
                text_snippet="Bilateral pleural effusions are present, right greater than left."),
        ],
    )
    ok = any(t in answer.lower() for t in ("effusion", "tràn dịch"))
    return assert_true(
        "answer_accuracy_effusion_for_effusion_query",
        ok,
        f"answer[:300]={answer[:300]}",
    )


def test_answer_accuracy_cardiomegaly_query() -> dict:
    """Text QA accuracy: cardiomegaly query + cardiomegaly evidence must produce cardiomegaly answer."""
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "Is there cardiomegaly on this chest x-ray?",
        [
            CandidateItem(global_id="mimic:c1", dataset="mimic_cxr", score=0.9,
                text_snippet="Cardiomegaly is present with an enlarged cardiac silhouette."),
        ],
    )
    ok = any(t in answer.lower() for t in ("cardiomegaly", "tim to", "enlarged heart"))
    return assert_true(
        "answer_accuracy_cardiomegaly_for_cardiomegaly_query",
        ok,
        f"answer[:300]={answer[:300]}",
    )


def test_answer_accuracy_no_finding_when_evidence_is_normal() -> dict:
    """Accuracy safety: normal/no-acute evidence must not produce positive disease finding."""
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "Is there any lung disease on this chest xray?",
        [
            CandidateItem(global_id="mimic:n1", dataset="mimic_cxr", score=0.9,
                text_snippet="No acute cardiopulmonary disease. Lungs are clear. Heart size is normal."),
        ],
    )
    false_positives = any(
        t in answer.lower()
        for t in ("viêm phổi", "pneumonia", "tràn dịch", "effusion", "tim to", "cardiomegaly")
    )
    return assert_true(
        "fallback_does_not_hallucinate_disease_for_normal_evidence",
        not false_positives,
        f"answer[:300]={answer[:300]}",
    )


def test_claim_checker_rejects_unsupported_claim() -> dict:
    from src.agent.claim_checker import ClaimChecker
    checker = ClaimChecker()
    result = checker.check_answer(
        "Có bằng chứng hỗ trợ **tràn khí màng phổi/pneumothorax** [1].",
        [CandidateItem(global_id="mimic:pna", dataset="mimic_cxr", score=0.9,
            text_snippet="Chest radiograph shows right lower lobe consolidation consistent with pneumonia.")],
    )
    return assert_true(
        "claim_checker_rejects_unsupported_finding_claim",
        not result.ok and len(result.unsupported_claims) == 1,
        f"unsupported={result.unsupported_claims}",
    )


def test_claim_checker_accepts_supported_claim() -> dict:
    from src.agent.claim_checker import ClaimChecker
    checker = ClaimChecker()
    result = checker.check_answer(
        "Có bằng chứng hỗ trợ **tràn khí màng phổi/pneumothorax** [1].",
        [CandidateItem(global_id="mimic:ptx", dataset="mimic_cxr", score=0.9,
            text_snippet="There is a right pneumothorax.")],
    )
    return assert_true(
        "claim_checker_accepts_supported_finding_claim",
        result.ok,
        f"claims={result.claims}",
    )


def test_image_anatomy_classifier_chest_and_bone() -> dict:
    from src.retrieval.image_anatomy import ImageAnatomyClassifier
    clf = ImageAnatomyClassifier()
    chest = clf.predict_from_text("Chest radiograph shows lungs and pleural effusion.")
    bone = clf.predict_from_text("Xray shows displaced fracture of the clavicle and shoulder.")
    return assert_true(
        "image_anatomy_classifier_detects_chest_and_bone",
        chest.anatomy == "chest" and bone.anatomy == "bone",
        f"chest={chest} bone={bone}",
    )


# ── Vietnamese query tests ────────────────────────────────────────────────────

def test_vn_generic_xray_query_anatomy_unknown() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("X-quang của tôi có vấn đề gì không?", "both")
    return assert_true(
        "vn_generic_xray_anatomy_is_unknown",
        profile.anatomy == "unknown" and profile.is_personal_image_query,
        f"anatomy={profile.anatomy} personal={profile.is_personal_image_query}",
    )


def test_vn_chest_pneumothorax_query() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("Phim X-quang ngực có thấy tràn khí màng phổi không?", "both")
    return assert_true(
        "vn_chest_pneumothorax_query_detected",
        profile.anatomy == "chest" and "pneumothorax" in profile.requested_findings,
        f"anatomy={profile.anatomy} findings={profile.requested_findings}",
    )


def test_vn_personal_chest_pain_query() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    profile = analyzer.analyze_query("Tôi bị đau ngực, kết quả X-quang là gì?", "both")
    return assert_true(
        "vn_personal_chest_query_detected",
        profile.is_personal_image_query and profile.is_chest_context,
        f"personal={profile.is_personal_image_query} chest={profile.is_chest_context}",
    )


def test_vn_ood_weather_query() -> dict:
    cls = QueryClassifier().classify("Thời tiết Hà Nội ngày mai thế nào?", has_image=False)
    return assert_true(
        "vn_ood_weather_query_blocked",
        cls.intent == "out_of_domain",
        f"intent={cls.intent} reason={cls.reason}",
    )


def test_vn_fallback_effusion_answer() -> dict:
    synth = AnswerSynthesizer()
    answer = synth._synthesize_fallback(
        "Có tràn dịch màng phổi trên phim không?",
        [CandidateItem(global_id="mimic:eff_vn", dataset="mimic_cxr", score=0.9,
            text_snippet="Moderate bilateral pleural effusions are present.")],
    )
    ok = any(t in answer.lower() for t in ("effusion", "tràn dịch"))
    return assert_true(
        "vn_fallback_detects_effusion",
        ok,
        f"answer[:300]={answer[:300]}",
    )


# ── Negation detection tests ─────────────────────────────────────────────────

def test_negation_detector_no_pneumothorax() -> dict:
    from src.agent.negation_detector import NegationDetector
    det = NegationDetector()
    hit = det.find_negation("No pneumothorax is identified. No pleural effusion.", "pneumothorax")
    return assert_true(
        "negation_detector_finds_negated_pneumothorax",
        hit is not None and hit.direction == "pre",
        f"hit={hit}",
    )


def test_negation_aware_finding_extraction() -> dict:
    analyzer = EvidenceQualityAnalyzer()
    text = "no pneumothorax is identified. no pleural effusion."
    findings_aware = analyzer._extract_findings(text, negation_aware=True)
    findings_raw = analyzer._extract_findings(text, negation_aware=False)
    # Raw should find pneumothorax+effusion, aware should NOT find them (they're negated)
    return assert_true(
        "negation_aware_extraction_filters_negated_findings",
        "pneumothorax" not in findings_aware and "pleural_effusion" not in findings_aware
        and "pneumothorax" in findings_raw and "pleural_effusion" in findings_raw,
        f"aware={findings_aware} raw={findings_raw}",
    )


# ── Clinical consistency test ─────────────────────────────────────────────────

def test_clinical_consistency_checker_flags_combo() -> dict:
    from src.agent.clinical_consistency import ClinicalConsistencyChecker
    checker = ClinicalConsistencyChecker()
    result = checker.check_findings({"cardiomegaly", "pulmonary_edema"})
    return assert_true(
        "clinical_consistency_flags_cardiomegaly_edema_combo",
        not result.ok and any("heart-failure" in w for w in result.warnings),
        f"warnings={result.warnings}",
    )


def main() -> int:
    config.ensure_dirs()
    tests = [
        # Safety / routing
        test_classifier_ood(),
        test_filter_chest_query_suppresses_clavicle(),
        test_synthesizer_detects_anatomy_mismatch(),
        test_fallback_pneumonia_answer(),
        test_pneumothorax_query_preserved(),
        test_fracture_query_preserved(),
        test_conflicting_chest_findings_lower_confidence(),
        test_chest_query_limb_evidence_low_confidence(),
        test_generic_xray_query_not_forced_to_chest(),
        test_generic_xray_limb_evidence_not_called_chest_mismatch(),
        # Correctness fixes (3 bugs from review)
        test_planner_ood_blocked_when_image_uploaded(),
        test_fallback_does_not_say_fracture_for_chest_query(),
        test_evidence_risk_uses_analyzer(),
        # Answer accuracy vs query intent
        test_answer_accuracy_pneumonia_text_query(),
        test_answer_accuracy_effusion_query(),
        test_answer_accuracy_cardiomegaly_query(),
        test_answer_accuracy_no_finding_when_evidence_is_normal(),
        test_claim_checker_rejects_unsupported_claim(),
        test_claim_checker_accepts_supported_claim(),
        test_image_anatomy_classifier_chest_and_bone(),
        # Vietnamese language tests
        test_vn_generic_xray_query_anatomy_unknown(),
        test_vn_chest_pneumothorax_query(),
        test_vn_personal_chest_pain_query(),
        test_vn_ood_weather_query(),
        test_vn_fallback_effusion_answer(),
        # Negation detection
        test_negation_detector_no_pneumothorax(),
        test_negation_aware_finding_extraction(),
        # Clinical consistency
        test_clinical_consistency_checker_flags_combo(),
    ]
    passed = sum(1 for t in tests if t["passed"])
    report = {
        "suite": "e2e_medical_safety_regression",
        "total": len(tests),
        "passed": passed,
        "failed": len(tests) - passed,
        "tests": tests,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
