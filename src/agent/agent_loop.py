"""
agent/agent_loop.py — Bounded tool-calling agent loop.

Implements the state-machine skeleton from PROJECT_GUIDE §7 with lightweight
product observability: latency, route logging, and graceful error handling.
"""
from __future__ import annotations

import config
from src.schema import AgentAnswer, CandidateItem
from src.agent.query_classifier import QueryClassifier
from src.agent.answer_synthesizer import AnswerSynthesizer
from src.agent.query_translator import QueryTranslator
from src.agent.llm_planner import LLMPlanner
from src.agent.telemetry import TelemetryCollector, Timer
from src.agent.evidence_quality import EvidenceQualityAnalyzer


class AgentLoop:
    """Bounded ReAct-style agent skeleton."""

    def __init__(self, text_retriever=None, image_retriever=None, reranker=None):
        self.classifier = QueryClassifier()
        self.translator = QueryTranslator()
        self.planner = LLMPlanner()
        self.synthesizer = AnswerSynthesizer()
        self.text_retriever = text_retriever
        self.image_retriever = image_retriever
        self.reranker = reranker
        self.max_tool_calls = config.AGENT_MAX_TOOL_CALLS
        self.telemetry = TelemetryCollector()
        self.evidence_quality = EvidenceQualityAnalyzer()

    @staticmethod
    def _infer_image_dataset_hint(query: str) -> str | None:
        """Infer an optional dataset/source hint from explicit query context.

        This is conservative: generic image questions are not forced into a
        dataset. The hint only helps source-aware reranking when the query
        itself names or strongly implies a known collection/workflow.
        """
        q = (query or "").lower()
        if "vqa-rad" in q or "vqa_rad" in q or "vqa rad" in q:
            return "vqa_rad"
        if any(term in q for term in (
            "pathvqa", "pathology", "histology", "microscope", "microscopy",
            "microscopic", "histopathology", "pathology slide", "pathology image",
        )):
            return "pathvqa"
        if any(term in q for term in (
            "mimic", "cxr", "chest x-ray report", "chest xray report",
            "chest radiograph", "chest xray", "portable chest",
        )):
            return "mimic_cxr"
        if "roco" in q or "caption" in q:
            return "roco"
        return None

    def run(self, query: str, image_path: str | None = None) -> AgentAnswer:
        telemetry = self.telemetry.start_run(query)
        with Timer() as timer:
            try:
                answer = self._run_impl(query, image_path=image_path)
                telemetry.route_log = list(answer.route_log)
                telemetry.tool_calls_used = answer.tool_calls_used
                telemetry.citation_count = len(answer.citations)
                telemetry.confidence = answer.confidence
                telemetry.is_ood = answer.confidence == "low" and answer.tool_calls_used == 0
                return answer
            except Exception as exc:
                # Product behavior: never crash the demo/UI; return safe low-confidence answer.
                telemetry.error = f"{type(exc).__name__}: {exc}"
                telemetry.confidence = "low"
                route_log = [f"ERROR {telemetry.error}"]
                return AgentAnswer(
                    query=query,
                    answer="Không thể hoàn tất truy vấn do lỗi hệ thống truy xuất. Vui lòng thử lại hoặc kiểm tra index/model.",
                    citations=[],
                    confidence="low",
                    route_log=route_log,
                    tool_calls_used=0,
                )
            finally:
                telemetry.latency_ms = round(timer.elapsed_ms, 1)
                self.telemetry.finish_run(telemetry)

    def _run_impl(self, query: str, image_path: str | None = None) -> AgentAnswer:
        route_log = []
        translation = self.translator.translate_for_retrieval(query)
        retrieval_query = translation.retrieval_query
        if translation.translated:
            route_log.append(
                f"TRANSLATE {translation.source_lang}->{translation.target_lang} "
                f"method={translation.method}: {retrieval_query}"
            )
        cls = self.classifier.classify(retrieval_query, has_image=image_path is not None)
        route_log.append(f"CLASSIFY modality={cls.modality_hint} intent={cls.intent} reason={cls.reason}")
        planned = self.planner.plan(retrieval_query, has_image=image_path is not None)
        route_name = None
        if planned is not None:
            route_name = planned.route
            route_log.append(f"PLAN llm route={planned.route} tools={planned.tools} reason={planned.reason}")

        modality_hint = cls.modality_hint
        intent = cls.intent
        if route_name == "out_of_domain":
            # Guardrail: do not let LLM planner override to OOD when image is uploaded
            # and rule classifier already determined this is an image-finding query.
            # Suppressing a personal medical image query as OOD is clinically unsafe.
            if image_path is not None and cls.modality_hint in {"image", "both"}:
                route_log.append("WARN planner_ood_override_blocked reason=image_upload_present")
            else:
                intent = "out_of_domain"
        elif route_name == "text":
            modality_hint = "text"
            intent = "factual_qa"
        elif route_name == "image":
            modality_hint = "image"
            intent = "image_finding"
        elif route_name == "image_to_text_multihop":
            modality_hint = "both"
            intent = "comparison"

        if intent == "out_of_domain":
            return AgentAnswer(
                query=query,
                answer="Câu hỏi nằm ngoài phạm vi dữ liệu y tế đã index.",
                citations=[],
                confidence="low",
                route_log=route_log,
                tool_calls_used=0,
            )

        candidates: list[CandidateItem] = []
        tool_calls = 0

        if modality_hint == "text" and self.text_retriever is not None:
            route_log.append("ACTION text_search")
            result = self.text_retriever.search(retrieval_query, top_k=config.RETRIEVAL_TOP_K_FINAL)
            route_log.append(f"OBSERVE text_candidates={len(result.candidates)} latency_ms={result.latency_ms:.1f}")
            candidates.extend(result.candidates)
            tool_calls += 1
        elif modality_hint in {"image", "both"} and self.image_retriever is not None:
            route_log.append("ACTION image_search")
            if image_path:
                query_aware = getattr(self.image_retriever, "search_by_image_with_query", None)
                if query_aware is not None:
                    result = query_aware(image_path, retrieval_query, top_k=config.RETRIEVAL_TOP_K_FINAL)
                else:
                    result = self.image_retriever.search_by_image(image_path, top_k=config.RETRIEVAL_TOP_K_FINAL)
            else:
                dataset_hint = self._infer_image_dataset_hint(retrieval_query)
                if dataset_hint:
                    route_log.append(f"SOURCE_HINT image_dataset={dataset_hint}")
                result = self.image_retriever.search_by_text(
                    retrieval_query,
                    top_k=config.RETRIEVAL_TOP_K_FINAL,
                    dataset_hint=dataset_hint,
                    expand_k=100 if dataset_hint else None,
                )
            image_candidates = list(result.candidates)
            route_log.append(f"OBSERVE image_candidates={len(image_candidates)} latency_ms={result.latency_ms:.1f}")
            candidates.extend(image_candidates)
            tool_calls += 1

            profile_for_hop = self.evidence_quality.analyze_query(retrieval_query, "both")
            wants_text_hop = (
                modality_hint == "both"
                or profile_for_hop.is_chest_context
                or bool(profile_for_hop.requested_findings)
                or any(term in retrieval_query.lower() for term in ("report", "linked", "caption", "explain", "determine whether"))
            )
            if wants_text_hop and self.text_retriever is not None and tool_calls < self.max_tool_calls:
                route_log.append(
                    "REPORT_LINKED_FALLBACK reason="
                    f"anatomy={profile_for_hop.anatomy} requested_findings="
                    f"{','.join(sorted(profile_for_hop.requested_findings)) or 'none'}"
                )
                linked_text_added = 0
                for img in image_candidates[: config.RETRIEVAL_TOP_K_FINAL]:
                    getter = getattr(self.text_retriever, "get_by_global_id", None)
                    linked = getter(img.global_id) if getter is not None else None
                    if linked is not None:
                        linked.score = max(float(linked.score), float(img.score))
                        candidates.append(linked)
                        linked_text_added += 1

                route_log.append(f"OBSERVE linked_text_candidates={linked_text_added}")

                if tool_calls < self.max_tool_calls:
                    route_log.append("ACTION text_search_multihop")
                    text_query = self._build_multihop_text_query(retrieval_query, image_candidates)
                    text_result = self.text_retriever.search(text_query, top_k=config.RETRIEVAL_TOP_K_FINAL)
                    route_log.append(f"OBSERVE text_multihop_candidates={len(text_result.candidates)} latency_ms={text_result.latency_ms:.1f}")
                    candidates.extend(text_result.candidates)
                    tool_calls += 1
        elif self.text_retriever is not None:
            route_log.append("ACTION text_search_fallback")
            result = self.text_retriever.search(retrieval_query, top_k=config.RETRIEVAL_TOP_K_FINAL)
            route_log.append(f"OBSERVE fallback_candidates={len(result.candidates)} latency_ms={result.latency_ms:.1f}")
            candidates.extend(result.candidates)
            tool_calls += 1

        if self.reranker is not None and candidates:
            route_log.append("ACTION rerank")
            candidates = self.reranker.rerank(retrieval_query, candidates, top_k=config.RETRIEVAL_TOP_K_FINAL)

        if candidates:
            before_filter = len(candidates)
            quality = self.evidence_quality.rerank_and_filter(retrieval_query, candidates, modality_hint)
            candidates = quality.candidates
            route_log.append(
                f"ACTION evidence_quality_filter kept={len(candidates)}/{before_filter} {quality.summary}"
            )
            for warning in quality.warnings:
                route_log.append(f"WARN evidence_quality={warning}")

        if not candidates:
            route_log.append("OBSERVE no_candidates")
            return AgentAnswer(
                query=query,
                answer=(
                    "Không tìm thấy bằng chứng phù hợp trong corpus đã index để trả lời chắc chắn cho câu hỏi này. "
                    "Mình không thể chẩn đoán trực tiếp từ triệu chứng hoặc ảnh của bạn khi không có bằng chứng truy xuất phù hợp. "
                    "Nếu đây là triệu chứng thật như đau ngực, khó thở, sốt cao, hoặc bất kỳ dấu hiệu cấp tính nào, "
                    "hãy liên hệ bác sĩ/cơ sở y tế để được đánh giá trực tiếp."
                ),
                citations=[],
                confidence="low",
                route_log=route_log,
                tool_calls_used=tool_calls,
            )

        answer = self.synthesizer.synthesize(query, candidates, route_log=route_log)
        answer.tool_calls_used = tool_calls
        return answer

    @staticmethod
    def _build_multihop_text_query(query: str, image_candidates: list[CandidateItem]) -> str:
        snippets = []
        for cand in image_candidates[:3]:
            snippet = cand.text_snippet or ""
            # Strip region-aware prefix if present so text search gets clean medical text.
            if "Region-aware match evidence:" in snippet:
                parts = snippet.split("\n", 1)
                snippet = parts[1] if len(parts) > 1 else snippet
            snippet = snippet.strip()[:240]
            if snippet:
                snippets.append(snippet)
        if not snippets:
            return query
        return query + "\nRetrieved image captions/reports:\n" + "\n".join(f"- {s}" for s in snippets)

    @staticmethod
    def _filter_candidates_for_query(query: str, candidates: list[CandidateItem], modality_hint: str) -> list[CandidateItem]:
        """Compatibility wrapper for tests and older scripts.

        New code should use EvidenceQualityAnalyzer directly so filtering,
        confidence hints, and route-log summaries stay centralized.
        """
        analyzer = EvidenceQualityAnalyzer()
        return analyzer.rerank_and_filter(
            query,
            candidates,
            modality_hint,
            top_k=config.RETRIEVAL_TOP_K_FINAL,
        ).candidates
