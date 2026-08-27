"""
eval/finegrained_eval.py — Fine-grained retrieval evaluation.

Compares chunk-level retrieval against document-level retrieval
to demonstrate the value of fine-grained chunking (PROJECT_GUIDE §8.2-8.3).

The comparison is done by:
1. Chunk-level: use the existing chunk_id / text from unified_corpus.jsonl
2. Document-level: aggregate chunks back to parent_global_id level
   and check if the correct parent is retrieved (but with more noise context).

Additionally measures:
- Context conciseness: average token count of retrieved chunks vs full document text
- Fine-grained adversarial accuracy: for cases where only 1 specific chunk
  (not the full document) matches the query.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class FineGrainedResult:
    """Results of chunk vs document comparison."""
    chunk_recall_at_5: float = 0.0
    doc_recall_at_5: float = 0.0
    chunk_avg_context_tokens: float = 0.0
    doc_avg_context_tokens: float = 0.0
    adversarial_chunk_accuracy: float = 0.0
    adversarial_doc_accuracy: float = 0.0
    improvement_pct: float = 0.0
    detail: list[dict] = field(default_factory=list)


class FineGrainedEvaluator:
    """Evaluator for chunk-level vs document-level retrieval.

    Works with the unified_corpus.jsonl to build parent-to-chunks mapping
    and compare retrieval at two granularity levels.
    """

    def __init__(self, corpus_path: Path | None = None):
        self.corpus_path = corpus_path
        self._parent_to_chunks: dict[str, list[dict]] = {}
        self._chunk_to_parent: dict[str, str] = {}
        self._loaded = False

    def _load_corpus(self) -> None:
        """Load corpus and build parent-child mappings."""
        if self._loaded or self.corpus_path is None:
            return
        if not self.corpus_path.exists():
            logger.warning(f"Corpus not found: {self.corpus_path}")
            return
        with open(self.corpus_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                parent_id = chunk.get("parent_global_id", "")
                chunk_id = chunk.get("chunk_id", "")
                self._parent_to_chunks.setdefault(parent_id, []).append(chunk)
                if chunk_id:
                    self._chunk_to_parent[chunk_id] = parent_id
        self._loaded = True
        logger.info(
            f"FineGrainedEvaluator loaded: "
            f"{len(self._parent_to_chunks)} parents, "
            f"{len(self._chunk_to_parent)} chunks"
        )

    def get_parent_text_length(self, parent_global_id: str) -> int:
        """Get total token count for all chunks under a parent."""
        self._load_corpus()
        chunks = self._parent_to_chunks.get(parent_global_id, [])
        return sum(len(c.get("text", "").split()) for c in chunks)

    def get_chunk_count(self, parent_global_id: str) -> int:
        """Get number of chunks under a parent record."""
        self._load_corpus()
        return len(self._parent_to_chunks.get(parent_global_id, []))

    def compare_chunk_vs_document(
        self,
        chunk_results: list[dict],
        gold_parent_ids: list[str],
        gold_chunk_ids: list[str] | None = None,
    ) -> FineGrainedResult:
        """Compare chunk-level vs document-level retrieval quality.

        Args:
            chunk_results: list of dicts with keys:
                - chunk_id, parent_global_id, text, score
            gold_parent_ids: correct parent global_ids for each query
            gold_chunk_ids: (optional) correct chunk_ids for adversarial eval

        Returns:
            FineGrainedResult with comparison metrics.
        """
        self._load_corpus()

        # Chunk-level: check if correct chunk_id or parent_id appears in top-5
        chunk_retrieved_parents = []
        chunk_context_tokens = []
        for r in chunk_results[:5]:
            parent = r.get("parent_global_id", "")
            chunk_retrieved_parents.append(parent)
            chunk_context_tokens.append(len(r.get("text", "").split()))

        # Document-level proxy: map chunks to parents, check parent match
        doc_retrieved_parents = list(dict.fromkeys(chunk_retrieved_parents))  # unique, order preserved

        chunk_hit = len(set(chunk_retrieved_parents) & set(gold_parent_ids)) > 0
        doc_hit = len(set(doc_retrieved_parents) & set(gold_parent_ids)) > 0

        chunk_avg_tokens = sum(chunk_context_tokens) / max(len(chunk_context_tokens), 1)
        doc_avg_tokens = 0.0
        for pid in doc_retrieved_parents[:5]:
            doc_avg_tokens += self.get_parent_text_length(pid)
        doc_avg_tokens = doc_avg_tokens / max(len(doc_retrieved_parents[:5]), 1)

        # Adversarial: only relevant if gold_chunk_ids provided
        adv_chunk_acc = 0.0
        adv_doc_acc = 0.0
        if gold_chunk_ids:
            retrieved_chunk_ids = [r.get("chunk_id", "") for r in chunk_results[:5]]
            adv_chunk_acc = float(len(set(retrieved_chunk_ids) & set(gold_chunk_ids)) > 0)
            adv_doc_acc = float(doc_hit)  # doc-level can't distinguish specific chunk

        improvement = 0.0
        if doc_avg_tokens > 0:
            improvement = round((1.0 - chunk_avg_tokens / doc_avg_tokens) * 100, 1)

        return FineGrainedResult(
            chunk_recall_at_5=float(chunk_hit),
            doc_recall_at_5=float(doc_hit),
            chunk_avg_context_tokens=round(chunk_avg_tokens, 1),
            doc_avg_context_tokens=round(doc_avg_tokens, 1),
            adversarial_chunk_accuracy=adv_chunk_acc,
            adversarial_doc_accuracy=adv_doc_acc,
            improvement_pct=improvement,
        )

    def batch_compare(
        self,
        queries_results: list[list[dict]],
        queries_gold_parents: list[list[str]],
    ) -> FineGrainedResult:
        """Run comparison across multiple queries and average."""
        if not queries_results:
            return FineGrainedResult()

        chunk_recalls = []
        doc_recalls = []
        chunk_tokens_list = []
        doc_tokens_list = []
        details = []

        for results, gold_parents in zip(queries_results, queries_gold_parents):
            r = self.compare_chunk_vs_document(results, gold_parents)
            chunk_recalls.append(r.chunk_recall_at_5)
            doc_recalls.append(r.doc_recall_at_5)
            chunk_tokens_list.append(r.chunk_avg_context_tokens)
            doc_tokens_list.append(r.doc_avg_context_tokens)
            details.append({
                "chunk_recall": r.chunk_recall_at_5,
                "doc_recall": r.doc_recall_at_5,
                "chunk_tokens": r.chunk_avg_context_tokens,
                "doc_tokens": r.doc_avg_context_tokens,
            })

        n = len(queries_results)
        avg_chunk_recall = sum(chunk_recalls) / n
        avg_doc_recall = sum(doc_recalls) / n
        avg_chunk_tokens = sum(chunk_tokens_list) / n
        avg_doc_tokens = sum(doc_tokens_list) / n

        improvement = 0.0
        if avg_doc_tokens > 0:
            improvement = round((1.0 - avg_chunk_tokens / avg_doc_tokens) * 100, 1)

        return FineGrainedResult(
            chunk_recall_at_5=round(avg_chunk_recall, 4),
            doc_recall_at_5=round(avg_doc_recall, 4),
            chunk_avg_context_tokens=round(avg_chunk_tokens, 1),
            doc_avg_context_tokens=round(avg_doc_tokens, 1),
            improvement_pct=improvement,
            detail=details,
        )
