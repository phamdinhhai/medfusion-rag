"""
scripts/run_finegrained_ablation.py — Ablation 3: Document-level vs Chunk-level.

Compares retrieval quality when using:
  (a) chunk-level: fine-grained text chunks as retrieval units
  (b) document-level proxy: mapping chunk results back to parent documents

Uses canonical gold IDs via src.eval.id_mapping so exact recall is not
corrupted by legacy eval-case ID formats.

Outputs: reports/m4_finegrained_ablation.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eval.finegrained_eval import FineGrainedEvaluator
from src.eval.id_mapping import gold_id_to_corpus_id, build_corpus_id_set
from src.retrieval.hybrid_text import HybridTextRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
logger = logging.getLogger(__name__)

REPORTS = config.REPORTS_DIR
TOP_K = 5
MAX_CASES = 200


def load_eval_cases() -> tuple[list[dict], Path | None]:
    """Load aligned eval cases if available, otherwise fallback to v2 full."""
    paths = [
        config.EVAL_DATA_DIR / "eval_cases_v2_aligned.json",
        config.EVAL_DATA_DIR / "eval_cases_v2_full.json",
        config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json",
        config.EVAL_CASES_FINAL,
    ]
    for p in paths:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                cases = json.load(f)
            logger.info(f"Loaded {len(cases)} eval cases from {p}")
            return cases, p
    logger.warning("No eval case file found.")
    return [], None


def canonical_gold(case: dict) -> str:
    """Return canonical gold parent ID for text cases."""
    raw = case.get("gold_text_id_canonical") or case.get("gold_text_id") or ""
    if not raw:
        return ""
    canonical = gold_id_to_corpus_id(raw)
    return canonical.split(":chunk:")[0] if ":chunk:" in canonical else canonical


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    evaluator = FineGrainedEvaluator(corpus_path=config.UNIFIED_CORPUS_PATH)
    corpus_ids = build_corpus_id_set(config.UNIFIED_CORPUS_PATH)

    logger.info("Loading text retriever (FAISS)...")
    retriever = HybridTextRetriever(use_faiss=True)
    retriever.load_faiss()
    retriever.load_bm25()

    cases, case_file = load_eval_cases()
    text_cases = [
        c for c in cases
        if c.get("modality", "text") in {"text", "text_only"}
        and (c.get("gold_text_id") or c.get("gold_text_id_canonical"))
    ]
    logger.info(f"Text cases with gold_text_id: {len(text_cases)}")

    sampled = text_cases[:MAX_CASES]
    logger.info(f"Running finegrained ablation on {len(sampled)} cases...")

    chunk_recalls = []
    doc_recalls = []
    chunk_tokens_all = []
    doc_tokens_all = []
    per_query = []
    mapped_gold_ids = 0
    existing_gold_ids = 0
    unmapped_examples = []

    t0 = time.time()
    for i, case in enumerate(sampled):
        query = case.get("query", "")
        if not query:
            continue

        raw_gold = case.get("gold_text_id_raw") or case.get("gold_text_id") or ""
        gold_parent = canonical_gold(case)
        if gold_parent:
            mapped_gold_ids += 1
        if gold_parent in corpus_ids:
            existing_gold_ids += 1
        else:
            unmapped_examples.append({"raw": raw_gold, "canonical": gold_parent, "query": query[:120]})

        try:
            result = retriever.search(query, top_k=TOP_K)
        except Exception as e:
            logger.warning(f"Search error case {i}: {e}")
            continue

        candidates = result.candidates
        retrieved_parents = [c.global_id for c in candidates]
        retrieved_chunks = [c.chunk_id or "" for c in candidates]

        # Chunk-level exact hit: either parent or chunk reference appears in candidate list.
        chunk_hit = float(gold_parent in retrieved_parents[:TOP_K]) if gold_parent else 0.0

        # Document-level proxy: deduplicate retrieved chunk parents.
        doc_parents = list(dict.fromkeys(retrieved_parents))
        doc_hit = float(gold_parent in doc_parents[:TOP_K]) if gold_parent else 0.0

        chunk_tokens = sum(len((c.text_snippet or "").split()) for c in candidates) / max(len(candidates), 1)
        doc_tokens_list = [evaluator.get_parent_text_length(pid) for pid in doc_parents[:TOP_K]]
        doc_tokens = sum(doc_tokens_list) / max(len(doc_tokens_list), 1)

        chunk_recalls.append(chunk_hit)
        doc_recalls.append(doc_hit)
        chunk_tokens_all.append(chunk_tokens)
        doc_tokens_all.append(doc_tokens)
        per_query.append({
            "query": query[:120],
            "raw_gold_id": raw_gold,
            "canonical_gold_parent": gold_parent,
            "gold_exists_in_corpus": gold_parent in corpus_ids,
            "chunk_hit": chunk_hit,
            "doc_hit": doc_hit,
            "retrieved_parents_top5": retrieved_parents[:TOP_K],
            "retrieved_chunks_top5": retrieved_chunks[:TOP_K],
            "chunk_tokens": round(chunk_tokens, 1),
            "doc_tokens": round(doc_tokens, 1),
        })

        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{len(sampled)} cases done...")

    elapsed = time.time() - t0
    n = len(per_query)
    if n == 0:
        logger.error("No results to aggregate — check retriever.")
        sys.exit(1)

    avg_chunk_recall = sum(chunk_recalls) / n
    avg_doc_recall = sum(doc_recalls) / n
    avg_chunk_tokens = sum(chunk_tokens_all) / n
    avg_doc_tokens = sum(doc_tokens_all) / n
    context_reduction = round((1 - avg_chunk_tokens / avg_doc_tokens) * 100, 1) if avg_doc_tokens > 0 else 0.0

    summary = {
        "ablation": "document_vs_chunk",
        "status": "DONE",
        "eval_case_file": str(case_file) if case_file else None,
        "cases_evaluated": n,
        "elapsed_seconds": round(elapsed, 1),
        "mapped_gold_ids": mapped_gold_ids,
        "existing_gold_ids": existing_gold_ids,
        "gold_id_existence_rate": round(existing_gold_ids / mapped_gold_ids, 4) if mapped_gold_ids else 0.0,
        "unmapped_or_missing_examples": unmapped_examples[:20],
        "chunk_recall_at_5": round(avg_chunk_recall, 4),
        "doc_recall_at_5": round(avg_doc_recall, 4),
        "chunk_avg_context_tokens": round(avg_chunk_tokens, 1),
        "doc_avg_context_tokens": round(avg_doc_tokens, 1),
        "context_reduction_pct": context_reduction,
        "interpretation": (
            f"After canonical gold ID alignment, chunk recall@5={avg_chunk_recall:.4f}, "
            f"doc recall@5={avg_doc_recall:.4f}. Chunk-level context averages "
            f"{avg_chunk_tokens:.0f} tokens vs doc-level {avg_doc_tokens:.0f} tokens, "
            f"a {context_reduction}% context reduction."
        ),
        "per_query": per_query[:50],
    }

    out = REPORTS / "m4_finegrained_ablation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("\n=== Fine-grained Ablation Results ===")
    logger.info(f"Cases: {n}")
    logger.info(f"Mapped gold IDs: {mapped_gold_ids}; exist in corpus: {existing_gold_ids}")
    logger.info(f"Chunk Recall@5: {avg_chunk_recall:.4f}")
    logger.info(f"Doc Recall@5:   {avg_doc_recall:.4f}")
    logger.info(f"Chunk context:  {avg_chunk_tokens:.1f} tokens")
    logger.info(f"Doc context:    {avg_doc_tokens:.1f} tokens")
    logger.info(f"Context reduction: {context_reduction}%")
    logger.info(f"Report saved: {out}")


if __name__ == "__main__":
    main()
