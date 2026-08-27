"""
agent/citation_binder.py — Validate and bind citations to retrieved candidates.

Prevents hallucinated citations: any citation in final answer must match one of the
retrieved top-k candidates passed to the LLM.
"""
from __future__ import annotations

from src.schema import CandidateItem, Citation


def _record_id_from_global_id(global_id: str) -> str:
    """Extract record_id from canonical global_id: dataset:split:record_id."""
    parts = global_id.split(":", 2)
    return parts[2] if len(parts) == 3 else global_id


def _clip_span(text: str | None, max_chars: int = 500) -> str | None:
    if not text:
        return None
    text = text.strip()
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


class CitationBinder:
    """Validates citations against retrieved candidates."""

    def validate(self, citations: list[Citation], candidates: list[CandidateItem]) -> tuple[bool, list[str]]:
        valid_ids = {c.global_id for c in candidates}
        errors = []
        for cit in citations:
            if cit.global_id not in valid_ids:
                errors.append(f"Citation global_id not in retrieved context: {cit.global_id}")
        return len(errors) == 0, errors

    def auto_bind(self, candidates: list[CandidateItem]) -> list[Citation]:
        """Create citations directly from candidates (safe fallback)."""
        citations = []
        for i, c in enumerate(candidates, 1):
            citations.append(Citation(
                ref=i,
                global_id=c.global_id,
                dataset=c.dataset,
                record_id=_record_id_from_global_id(c.global_id),
                image_path=c.image_path,
                text_span=_clip_span(c.text_snippet),
            ))
        return citations
