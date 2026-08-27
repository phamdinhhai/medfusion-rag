"""
scripts/run_concept_filter_smoke.py — Smoke-test ROCO CUI concept filtering.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.concept_filter import ConceptFilter
from src.retrieval.image_retriever import ImageRetriever


def main() -> None:
    query = "Find ROCO concept images with C0041618"
    concept_filter = ConceptFilter()
    cuis = concept_filter.expand_query_cuis(query)
    retriever = ImageRetriever(use_faiss=True)
    result = retriever.search_by_text(query, top_k=5)

    payload = {
        "query": query,
        "expanded_cuis": cuis,
        "results": [
            {
                "rank": i,
                "global_id": c.global_id,
                "dataset": c.dataset,
                "score": c.score,
                "cui": c.cui,
                "text": c.text_snippet,
                "cui_overlap": sorted(set(c.cui or []) & set(cuis)),
            }
            for i, c in enumerate(result.candidates, 1)
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
