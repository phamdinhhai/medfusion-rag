"""
agent/answer_synthesizer.py — Grounded answer synthesis.

Initial implementation provides extractive fallback. API-based LLM synthesis will be
plugged in later once retrieval is indexed and evaluated.
"""
from __future__ import annotations

import re

import config
from src.schema import AgentAnswer, CandidateItem
from src.agent.citation_binder import CitationBinder
from src.agent.llm_client import LLMClient
from src.agent.citation_checker import CitationChecker
from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.agent.claim_checker import ClaimChecker
from src.retrieval.sentence_extractor import SentenceExtractor


class AnswerSynthesizer:
    """Creates grounded answers from retrieved candidates."""

    def __init__(self):
        self.binder = CitationBinder()
        self.llm = LLMClient()
        self.citation_checker = CitationChecker()
        self.evidence_quality = EvidenceQualityAnalyzer()
        self.claim_checker = ClaimChecker()
        self.sentence_extractor = SentenceExtractor()

    def synthesize(self, query: str, candidates: list[CandidateItem], route_log: list[str] | None = None) -> AgentAnswer:
        if not candidates:
            return AgentAnswer(
                query=query,
                answer="Không tìm thấy thông tin phù hợp trong dữ liệu đã index.",
                citations=[],
                confidence="low",
                route_log=route_log or [],
            )

        # Safe citations are always auto-bound from retrieved candidates first.
        top = candidates[:3]
        citations = self.binder.auto_bind(top)

        if self.llm.is_available():
            try:
                answer = self._synthesize_with_llm(query, top)
                check = self.citation_checker.check_answer(answer, {c.ref for c in citations})
                if check.invalid_refs:
                    answer = self.citation_checker.remove_invalid_refs(answer, check.invalid_refs)
                check_logs = [f"WARN citation_check={w}" for w in check.warnings]
                quality = self.evidence_quality.rerank_and_filter(query, top, "both")
                evidence_risk = self._evidence_risk(query, top)
                if evidence_risk:
                    check_logs.append(f"WARN evidence_risk={evidence_risk}")
                if quality.warnings:
                    check_logs.extend(f"WARN synthesis_quality={w}" for w in quality.warnings)
                confidence = "low" if evidence_risk == "strong_anatomy_mismatch" else quality.confidence_hint
                if not check.ok:
                    confidence = "low"
                claim_check = self.claim_checker.check_answer(answer, top)
                if claim_check.unsupported_claims:
                    check_logs.append(f"WARN unsupported_claims={len(claim_check.unsupported_claims)}")
                    confidence = "low"
                return AgentAnswer(
                    query=query,
                    answer=answer,
                    citations=citations,
                    confidence=confidence,
                    tool_calls_used=0,
                    route_log=(route_log or []) + [f"ACTION llm_synthesize provider={self.llm.provider} model={self.llm.model}"] + check_logs,
                )
            except Exception as exc:  # noqa: BLE001 - keep local fallback robust
                route_log = (route_log or []) + [f"WARN llm_synthesize_failed={type(exc).__name__}"]

        # Safe extractive/heuristic fallback. This path is used when LLM synthesis is
        # disabled or no API key is configured. It should still answer the user's
        # intent directly while staying grounded in retrieved evidence.
        answer = self._synthesize_fallback(query, top)
        quality = self.evidence_quality.rerank_and_filter(query, top, "both")
        claim_check = self.claim_checker.check_answer(answer, top)
        final_confidence = "low" if claim_check.unsupported_claims else quality.confidence_hint
        extra_logs = [f"WARN unsupported_claims={len(claim_check.unsupported_claims)}"] if claim_check.unsupported_claims else []
        return AgentAnswer(
            query=query,
            answer=answer,
            citations=citations,
            confidence=final_confidence,
            tool_calls_used=0,
            route_log=(route_log or []) + extra_logs,
        )

    def _synthesize_with_llm(self, query: str, candidates: list[CandidateItem]) -> str:
        evidence_lines = []
        for i, c in enumerate(candidates, 1):
            snippet = (c.text_snippet or "").strip()
            if len(snippet) > 1200:
                snippet = snippet[:1200] + "..."
            evidence_lines.append(
                f"[{i}] dataset={c.dataset} global_id={c.global_id}\n{snippet}"
            )
        evidence = "\n\n".join(evidence_lines)
        quality = self.evidence_quality.rerank_and_filter(query, candidates, "both")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful medical multimodal RAG assistant. Answer in Vietnamese. "
                    "Use only the retrieved evidence and cite factual claims with [1], [2], etc. "
                    "Do not invent citations or findings. If evidence is weak, mismatched, or inconsistent, say so clearly. "
                    "For uploaded medical images or personal questions, do NOT say 'you have' a definitive disease; say the image/evidence may suggest findings and recommend clinician/radiologist review. "
                    "Do not present all retrieved findings as belonging to the same patient; retrieved items may be similar cases from different patients. "
                    "State the 1-2 most supported findings first. Mention alternative/noisy findings only as uncertainty, not as primary diagnosis. "
                    "If the question asks about a chest X-ray/lung problem but evidence is about shoulder/clavicle/bone trauma, treat that as retrieval mismatch and do not diagnose clavicle fracture unless the user asked about trauma. "
                    "Prefer concise structure: most supported finding, supporting evidence, uncertainty/next step."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Evidence quality summary:\n{quality.summary}\n\n"
                    f"Retrieved evidence:\n{evidence}\n\n"
                    "Write a concise, clinically cautious Vietnamese answer with valid citations. "
                    "If evidence does not match the question, state that retrieval is insufficient instead of forcing a diagnosis. "
                    "Do not list conflicting findings as equal diagnoses; prioritize the most-supported finding from the evidence quality summary."
                ),
            },
        ]
        return self.llm.generate(
            messages,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        ).text

    def _synthesize_fallback(self, query: str, candidates: list[CandidateItem]) -> str:
        """Grounded rule-based fallback used when LLM synthesis is unavailable.

        The fallback intentionally remains conservative: it can state likely
        findings/diagnostic possibilities only when query terms and retrieved
        evidence support them, and it always cites the evidence numbers.
        """
        query_l = query.lower()
        snippets = [(c.text_snippet or "").strip() for c in candidates]
        evidence_l = "\n".join(snippets).lower()
        refs = self._available_refs(snippets)
        evidence_summary = self._format_evidence_bullets(snippets)
        quality = self.evidence_quality.rerank_and_filter(query, candidates, "both")
        supported = set(quality.most_supported_findings)
        conflicts = set(quality.conflicting_findings)
        strong_mismatch = (
            "no_chest_anatomy_evidence" in quality.warnings
            or (
                "mixed_or_conflicting_findings" in quality.warnings
                and quality.confidence_hint == "low"
                and not quality.profile.is_trauma_context
            )
        )

        is_image_query = any(c.image_path for c in candidates) or any(
            token in query_l for token in ["image", "x-ray", "xray", "radiograph", "film", "ảnh"]
        )
        asks_diagnosis = any(
            token in query_l
            for token in [
                "diagnosis",
                "likely",
                "what wrong",
                "what's wrong",
                "what is wrong",
                "bị gì",
                "chẩn đoán",
            ]
        )

        finding_lines: list[str] = []
        # Render findings in evidence-strength order from quality analyzer
        FINDING_LABELS = {
            "pneumonia_or_consolidation": "viêm phổi (pneumonia) hoặc đông đặc/opacity phổi",
            "pleural_effusion": "tràn dịch màng phổi",
            "pneumothorax": "tràn khí màng phổi/pneumothorax",
            "atelectasis": "xẹp phổi/atelectasis",
            "pulmonary_edema": "phù phổi/pulmonary edema",
            "cardiomegaly": "tim to/cardiomegaly",
            "fracture_or_trauma": "tổn thương xương hoặc gãy xương",
            "mass_or_nodule": "khối/nốt/tổn thương dạng lesion",
            "aortic_pathology": "bệnh lý động mạch chủ",
            "pericardial_effusion": "tràn dịch màng ngoài tim",
            "airway_obstruction": "tắc nghẽn đường thở hoặc hạch",
            "lung_collapse": "xẹp phổi hoàn toàn",
        }
        for finding in quality.most_supported_findings:
            if strong_mismatch:
                break
            if finding == "normal_or_no_acute":
                continue
            if finding in conflicts and not (quality.profile.is_trauma_context and finding == "pneumothorax"):
                continue
            if finding not in supported:
                continue
            label = FINDING_LABELS.get(finding)
            if not label:
                continue
            if finding == "fracture_or_trauma":
                finding_lines.append(f"Các ảnh/báo cáo tương tự mô tả **{label}** {refs}.")
            else:
                finding_lines.append(f"Có bằng chứng hỗ trợ **{label}** {refs}.")

        if finding_lines:
            if is_image_query:
                header = (
                    "Mình không thể chẩn đoán trực tiếp tình trạng của bạn chỉ từ ảnh upload. "
                    "Tuy nhiên, dựa trên các ảnh/báo cáo tương tự được hệ thống truy xuất, các dấu hiệu đáng chú ý là:"
                )
            elif asks_diagnosis:
                header = "Dựa trên truy vấn và bằng chứng truy xuất, câu trả lời trực tiếp là:"
            else:
                header = "Dựa trên bằng chứng truy xuất, các điểm chính là:"
            return header + "\n\n" + "\n".join(f"- {line}" for line in finding_lines) + "\n\n" + self._format_evidence_bullets(snippets, quality.profile.requested_findings) + self._safety_note()

        return (
            "Dựa trên các nguồn truy xuất được, hệ thống chưa đủ bằng chứng để đưa ra một kết luận chẩn đoán cụ thể. "
            "Các đoạn/ảnh liên quan nhất là:\n"
            + self._format_evidence_bullets(snippets)
            + self._safety_note()
        )

    @staticmethod
    def _mentions_any(text: str, terms: list[str]) -> bool:
        return any(term in text for term in terms)

    @staticmethod
    def _available_refs(snippets: list[str]) -> str:
        refs = [f"[{i}]" for i, s in enumerate(snippets, 1) if s]
        return ", ".join(refs) if refs else "[1]"

    def _format_evidence_bullets(self, snippets: list[str], requested_findings: set[str] | None = None) -> str:
        bullets = []
        for i, snippet in enumerate(snippets, 1):
            clean = self.sentence_extractor.compress_snippet(snippet, requested_findings=requested_findings)
            if clean:
                bullets.append(f"[{i}] {clean}")
        if not bullets:
            return "\nKhông có snippet văn bản đủ rõ trong các nguồn truy xuất."
        return "\n**Bằng chứng truy xuất:**\n" + "\n".join(bullets)

    @staticmethod
    def _safety_note() -> str:
        return (
            "\n\nLưu ý: đây là câu trả lời hỗ trợ truy xuất thông tin, không thay thế chẩn đoán của bác sĩ. "
            "Nếu đây là ảnh hoặc triệu chứng của bạn, nên trao đổi với chuyên gia y tế/radiologist."
        )

    @staticmethod
    def _evidence_risk(query: str, candidates: list[CandidateItem]) -> str | None:
        quality = EvidenceQualityAnalyzer().rerank_and_filter(query, candidates, "both")
        if "no_chest_anatomy_evidence" in quality.warnings:
            return "strong_anatomy_mismatch"
        if any(w.startswith("noisy_anatomy_evidence") for w in quality.warnings):
            return "possible_anatomy_mismatch"
        if "mixed_or_conflicting_findings" in quality.warnings and quality.confidence_hint == "low":
            return "conflicting_evidence"
        return None
