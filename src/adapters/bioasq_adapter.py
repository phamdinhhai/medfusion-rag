"""
adapters/bioasq_adapter.py — Adapter for BioASQ dataset.

Key challenge: text field has format `<answer> ... <context> ...`
embedded in a single string.  Must parse and separate these BEFORE chunking.

Strategy:
  1. Parse `<answer>` and `<context>` tags from text field
  2. Store parsed answer in `answer` field  
  3. Store parsed context in `text` field (this gets chunked later)
  4. If no tags found, keep text as-is
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Generator, Optional, Tuple

from src.schema import CanonicalRecord

logger = logging.getLogger(__name__)

# Regex to match <answer> ... <context> ... pattern
_RE_ANSWER_CONTEXT = re.compile(
    r"<answer>\s*(.*?)\s*<context>\s*(.*)",
    re.DOTALL | re.IGNORECASE,
)


def _parse_answer_context(text: str) -> Tuple[Optional[str], str]:
    """
    Parse BioASQ text field that contains <answer> and <context> markers.
    
    Returns:
        Tuple of (parsed_answer, parsed_context).
        If no markers found, returns (None, original_text).
    """
    m = _RE_ANSWER_CONTEXT.search(text)
    if m:
        answer = m.group(1).strip()
        context = m.group(2).strip()
        return answer, context
    
    # Try just <answer> without <context>
    m_answer = re.search(r"<answer>\s*(.*?)(?:<|$)", text, re.DOTALL | re.IGNORECASE)
    if m_answer:
        answer = m_answer.group(1).strip()
        # Remainder is context
        context = text[m_answer.end():].strip()
        if not context:
            context = text  # fallback: use full text
        return answer, context
    
    return None, text


def load(processed_path: Path) -> Generator[CanonicalRecord, None, None]:
    """
    Yield CanonicalRecord instances from bioasq_processed.jsonl.
    
    Parses <answer>/<context> tags from the text field.
    """
    count = 0
    skipped = 0
    parsed_count = 0

    with open(processed_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[bioasq] Line {line_no}: JSON decode error — {e}")
                skipped += 1
                continue

            record_id = raw.get("record_id", f"bioasq-line-{line_no}")
            split = raw.get("split", "unknown")
            text_raw = (raw.get("text") or "").strip()
            question = (raw.get("question") or "").strip()

            if not text_raw:
                logger.debug(f"[bioasq] Line {line_no}: empty text, skipping")
                skipped += 1
                continue

            # Parse <answer>/<context> markers
            parsed_answer, parsed_context = _parse_answer_context(text_raw)
            
            if parsed_answer is not None:
                parsed_count += 1

            # Use the original answer field if no parsed answer found
            raw_answer = (raw.get("answer") or "").strip()
            answer = parsed_answer or raw_answer or None
            
            # Context is the cleaned text for chunking (no markers)
            text = parsed_context

            if not text:
                logger.debug(f"[bioasq] Line {line_no}: empty context after parsing, skipping")
                skipped += 1
                continue

            yield CanonicalRecord(
                dataset="bioasq",
                split=split,
                record_id=record_id,
                question=question or None,
                answer=answer,
                text=text,
                image_path=None,    # bioasq is text-only
                modality="text_only",
                metadata=raw.get("metadata", {}),
            )
            count += 1

    logger.info(
        f"[bioasq] Loaded {count} records, skipped {skipped}, "
        f"parsed <answer>/<context> in {parsed_count} records"
    )
