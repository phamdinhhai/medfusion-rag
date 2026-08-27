"""
eval/citation_eval.py — Citation validity metrics.
"""
from __future__ import annotations

from src.schema import AgentAnswer


class CitationEvaluator:
    """Evaluates citation presence and traceability."""

    def has_citation(self, answer: AgentAnswer) -> bool:
        return len(answer.citations) > 0

    def citation_rate(self, answers: list[AgentAnswer]) -> float:
        if not answers:
            return 0.0
        return sum(self.has_citation(a) for a in answers) / len(answers)
