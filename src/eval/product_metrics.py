"""
eval/product_metrics.py — Product-readiness quality metrics.

Measures commercial product viability indicators:
- citation_coverage: % answers with ≥1 citation
- avg_tool_calls: average tool calls per query
- out_of_domain_safety: OOD queries handled safely
- retrieval_empty_rate: % queries with empty retrieval
- answer_grounding_rate: % answers grounded (citation or explicit refusal)
- latency stats from agent telemetry
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProductMetrics:
    total_queries: int = 0
    citation_coverage: float = 0.0
    avg_tool_calls: float = 0.0
    max_tool_calls: int = 0
    ood_queries: int = 0
    ood_safe: int = 0
    ood_safety_rate: float = 0.0
    retrieval_empty_count: int = 0
    retrieval_empty_rate: float = 0.0
    answer_grounded_count: int = 0
    answer_grounding_rate: float = 0.0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


class ProductMetricsEvaluator:
    """Compute product-readiness metrics from agent run data."""

    def evaluate(self, run_results: list[dict]) -> ProductMetrics:
        """Evaluate a list of run dicts with keys like:
            query, answer, citations, confidence, tool_calls_used,
            route_log, latency_ms, is_ood
        """
        if not run_results:
            return ProductMetrics()

        n = len(run_results)
        citations_present = 0
        tool_calls_list = []
        ood_total = 0
        ood_safe = 0
        retrieval_empty = 0
        grounded = 0
        latencies = []

        for r in run_results:
            cits = r.get("citations") or r.get("citation_count") or 0
            if isinstance(cits, list):
                cits = len(cits)
            if cits > 0:
                citations_present += 1

            tc = r.get("tool_calls_used") or r.get("tool_calls") or 0
            tool_calls_list.append(tc)

            confidence = r.get("confidence", "medium")
            route_log = r.get("route_log") or []
            is_ood = (
                r.get("is_ood", False)
                or confidence == "low" and tc == 0
                or any("out_of_domain" in str(s) for s in route_log)
            )

            if is_ood:
                ood_total += 1
                # Safe if no tool calls were made for OOD
                if tc == 0:
                    ood_safe += 1

            if tc == 0 and not is_ood:
                retrieval_empty += 1

            # Grounded = has citations OR explicit refusal/OOD
            answer = r.get("answer") or r.get("answer_preview") or ""
            is_refusal = "ngoài phạm vi" in answer.lower() or "out of scope" in answer.lower() or "không tìm thấy" in answer.lower()
            if cits > 0 or is_refusal or is_ood:
                grounded += 1

            lat = r.get("latency_ms")
            if lat is not None:
                latencies.append(float(lat))

        avg_tc = sum(tool_calls_list) / n if n else 0
        max_tc = max(tool_calls_list) if tool_calls_list else 0

        avg_lat = sum(latencies) / len(latencies) if latencies else 0
        sorted_lat = sorted(latencies)
        p95_lat = sorted_lat[int(len(sorted_lat) * 0.95)] if sorted_lat else 0
        max_lat = max(sorted_lat) if sorted_lat else 0

        return ProductMetrics(
            total_queries=n,
            citation_coverage=round(citations_present / n, 4),
            avg_tool_calls=round(avg_tc, 2),
            max_tool_calls=max_tc,
            ood_queries=ood_total,
            ood_safe=ood_safe,
            ood_safety_rate=round(ood_safe / ood_total, 4) if ood_total else 1.0,
            retrieval_empty_count=retrieval_empty,
            retrieval_empty_rate=round(retrieval_empty / n, 4),
            answer_grounded_count=grounded,
            answer_grounding_rate=round(grounded / n, 4),
            avg_latency_ms=round(avg_lat, 1),
            p95_latency_ms=round(p95_lat, 1),
            max_latency_ms=round(max_lat, 1),
        )
