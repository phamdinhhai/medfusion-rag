"""
eval/retrieval_eval.py — Retrieval metrics (Recall@k, Precision@k, MRR).

Provides both standalone metric functions and a batch-level RetrievalEvaluator
class that works with lists of (retrieved_ids, gold_ids) pairs.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & set(gold_ids)) / len(set(gold_ids))


def precision_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(retrieved_ids[:k]) & set(gold_ids)) / k


def mrr(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    gold = set(gold_ids)
    for i, rid in enumerate(retrieved_ids, 1):
        if rid in gold:
            return 1.0 / i
    return 0.0


@dataclass
class EvalResult:
    """Aggregated retrieval evaluation result."""
    count: int = 0
    recall_at_5: float = 0.0
    precision_at_5: float = 0.0
    mrr_score: float = 0.0
    per_query: list[dict] = field(default_factory=list)


class RetrievalEvaluator:
    """Runs retrieval metrics over eval cases.

    Usage:
        evaluator = RetrievalEvaluator(k=5)
        result = evaluator.evaluate(pairs)

    where pairs is a list of (retrieved_ids: list[str], gold_ids: list[str]).
    """

    def __init__(self, k: int = 5):
        self.k = k

    def evaluate(
        self,
        pairs: list[tuple[list[str], list[str]]],
    ) -> EvalResult:
        """Evaluate retrieval quality over a batch of (retrieved, gold) pairs."""
        if not pairs:
            return EvalResult()

        recalls = []
        precisions = []
        mrrs = []
        per_query = []

        for retrieved_ids, gold_ids in pairs:
            r = recall_at_k(retrieved_ids, gold_ids, self.k)
            p = precision_at_k(retrieved_ids, gold_ids, self.k)
            m = mrr(retrieved_ids, gold_ids)
            recalls.append(r)
            precisions.append(p)
            mrrs.append(m)
            per_query.append({
                "recall": round(r, 4),
                "precision": round(p, 4),
                "mrr": round(m, 4),
                "retrieved_top_k": retrieved_ids[: self.k],
                "gold": gold_ids,
            })

        return EvalResult(
            count=len(pairs),
            recall_at_5=round(sum(recalls) / len(recalls), 4),
            precision_at_5=round(sum(precisions) / len(precisions), 4),
            mrr_score=round(sum(mrrs) / len(mrrs), 4),
            per_query=per_query,
        )

    def evaluate_by_group(
        self,
        pairs: list[tuple[list[str], list[str]]],
        group_keys: list[str],
    ) -> dict[str, EvalResult]:
        """Group pairs by key and evaluate each group separately."""
        groups: dict[str, list[tuple[list[str], list[str]]]] = {}
        for (retrieved, gold), key in zip(pairs, group_keys):
            groups.setdefault(key, []).append((retrieved, gold))
        return {key: self.evaluate(group_pairs) for key, group_pairs in groups.items()}
