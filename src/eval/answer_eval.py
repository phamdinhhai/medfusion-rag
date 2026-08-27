"""
eval/answer_eval.py — Answer quality metrics.

Provides Exact Match, Token-level F1, and a batch-level AnswerEvaluator.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def exact_match(pred: str, gold: str) -> float:
    return float(pred.strip().lower() == gold.strip().lower())


def token_f1(pred: str, gold: str) -> float:
    pred_toks = pred.lower().split()
    gold_toks = gold.lower().split()
    if not pred_toks or not gold_toks:
        return 0.0
    common = set(pred_toks) & set(gold_toks)
    if not common:
        return 0.0
    precision = len(common) / len(pred_toks)
    recall = len(common) / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


@dataclass
class AnswerEvalResult:
    """Aggregated answer quality metrics."""
    count: int = 0
    avg_exact_match: float = 0.0
    avg_token_f1: float = 0.0
    per_query: list[dict] = field(default_factory=list)


class AnswerEvaluator:
    """Batch-level answer quality evaluator.

    Usage:
        evaluator = AnswerEvaluator()
        result = evaluator.evaluate(pairs)

    where pairs is a list of (predicted_answer, gold_answer).
    """

    def evaluate(
        self,
        pairs: list[tuple[str, str]],
    ) -> AnswerEvalResult:
        """Evaluate answer quality over (pred, gold) pairs."""
        if not pairs:
            return AnswerEvalResult()

        ems = []
        f1s = []
        per_query = []

        for pred, gold in pairs:
            em = exact_match(pred, gold)
            f1 = token_f1(pred, gold)
            ems.append(em)
            f1s.append(f1)
            per_query.append({
                "exact_match": em,
                "token_f1": round(f1, 4),
                "pred": pred[:200],
                "gold": gold[:200],
            })

        return AnswerEvalResult(
            count=len(pairs),
            avg_exact_match=round(sum(ems) / len(ems), 4),
            avg_token_f1=round(sum(f1s) / len(f1s), 4),
            per_query=per_query,
        )
