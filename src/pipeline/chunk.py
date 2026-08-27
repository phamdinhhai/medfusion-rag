"""
pipeline/chunk.py — Text chunking for fine-grained retrieval.

Core of the "fine-grained" claim: retrieval at chunk level, NOT document level.

Chunking strategy per dataset:
  - medqa   : passthrough (MCQ is atomic unit)
  - bioasq  : sentence-level chunking of context, group 2-3 short sentences
  - vqa_rad : passthrough (granularity = image, not text)
  - pathvqa : passthrough (granularity = image, not text)
  - roco    : passthrough (caption is atomic)
  - mimic_cxr: sentence-level per section (Findings/Impression split by adapter)

Output: List[ChunkRecord] per CanonicalRecord
"""
from __future__ import annotations

import logging
import re
from typing import List

from src.schema import CanonicalRecord, ChunkRecord

logger = logging.getLogger(__name__)

# Datasets that need sentence-level chunking
_SENTENCE_CHUNK_DATASETS = {"bioasq", "mimic_cxr"}

# Min chars to keep a chunk
_MIN_CHARS = 50


def _sentence_split(text: str) -> list[str]:
    """
    Split text into sentences using simple regex (no NLTK dependency for speed).
    Fallback to NLTK if available for better accuracy.
    """
    try:
        import nltk
        sentences = nltk.sent_tokenize(text)
    except Exception:
        # Regex fallback — split on . ! ? followed by space/newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
    
    return [s.strip() for s in sentences if s.strip()]


def _group_sentences(sentences: list[str], max_chars: int = 500) -> list[str]:
    """
    Group consecutive short sentences into chunks of ~max_chars characters.
    Ensures no chunk exceeds max_chars, but tries to keep related sentences together.
    """
    if not sentences:
        return []
    
    groups: list[str] = []
    current_group: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        
        if current_len + sent_len + 1 > max_chars and current_group:
            # Flush current group
            groups.append(" ".join(current_group))
            current_group = [sent]
            current_len = sent_len
        else:
            current_group.append(sent)
            current_len += sent_len + 1  # +1 for space
    
    if current_group:
        groups.append(" ".join(current_group))
    
    return groups


class Chunker:
    """
    Converts CanonicalRecord → List[ChunkRecord].
    
    Text-heavy datasets (bioasq, mimic_cxr) are chunked at sentence level.
    Image/short-answer datasets are returned as single chunks.
    """

    def __init__(self, max_chars: int = 600, min_chars: int = _MIN_CHARS):
        self.max_chars = max_chars
        self.min_chars = min_chars

    def chunk(self, record: CanonicalRecord) -> List[ChunkRecord]:
        """
        Convert a CanonicalRecord into one or more ChunkRecords.
        
        Returns a list (usually length 1 for short records, multiple for long text).
        """
        if record.dataset in _SENTENCE_CHUNK_DATASETS:
            return self._chunk_by_sentence(record)
        else:
            return self._chunk_passthrough(record)

    def _chunk_passthrough(self, record: CanonicalRecord) -> List[ChunkRecord]:
        """Return the entire text as a single chunk (no further splitting)."""
        text = record.text.strip()
        if not text or len(text) < self.min_chars:
            # Still create 1 chunk even if short — for completeness
            if not text:
                return []
        
        return [
            ChunkRecord(
                chunk_id=f"{record.global_id}:chunk:0",
                parent_global_id=record.global_id,
                dataset=record.dataset,
                split=record.split,
                text=text,
                char_start=0,
                char_end=len(text),
                modality=record.modality,
                image_path=record.image_path,
                metadata=record.metadata,
            )
        ]

    def _chunk_by_sentence(self, record: CanonicalRecord) -> List[ChunkRecord]:
        """
        Split text into sentence-level chunks.
        
        For mimic_cxr: uses pre-detected sections (Findings / Impression).
        For bioasq: uses context portion (already parsed by adapter).
        """
        text = record.text.strip()
        if not text:
            return []

        # For mimic_cxr: chunk sections separately (Findings vs Impression)
        if record.dataset == "mimic_cxr":
            sections = record.metadata.get("sections", {})
            if sections.get("has_sections"):
                chunks = []
                chunk_n = 0

                for section_name in ["findings", "impression"]:
                    section_text = sections.get(section_name, "").strip()
                    if not section_text:
                        continue
                    
                    section_chunks = self._split_section(
                        text=section_text,
                        full_text_offset=text.find(section_text),
                        section_label=section_name,
                        record=record,
                        start_n=chunk_n,
                    )
                    chunks.extend(section_chunks)
                    chunk_n += len(section_chunks)
                
                return chunks if chunks else self._chunk_passthrough(record)

        # Default: chunk entire text
        sentences = _sentence_split(text)
        groups = _group_sentences(sentences, max_chars=self.max_chars)

        chunks = []
        offset = 0
        for n, group_text in enumerate(groups):
            if len(group_text) < self.min_chars:
                continue
            
            # Find actual char position in original text
            char_start = text.find(group_text, offset)
            if char_start == -1:
                char_start = offset
            char_end = char_start + len(group_text)
            offset = char_end

            chunks.append(
                ChunkRecord(
                    chunk_id=f"{record.global_id}:chunk:{n}",
                    parent_global_id=record.global_id,
                    dataset=record.dataset,
                    split=record.split,
                    text=group_text,
                    char_start=char_start,
                    char_end=char_end,
                    modality=record.modality,
                    image_path=record.image_path,
                    metadata=record.metadata,
                )
            )

        return chunks if chunks else self._chunk_passthrough(record)

    def _split_section(
        self,
        text: str,
        full_text_offset: int,
        section_label: str,
        record: CanonicalRecord,
        start_n: int,
    ) -> List[ChunkRecord]:
        """Helper: chunk a single section (findings or impression)."""
        sentences = _sentence_split(text)
        groups = _group_sentences(sentences, max_chars=self.max_chars)
        
        chunks = []
        offset = 0
        for n, group_text in enumerate(groups):
            if len(group_text) < self.min_chars:
                continue
            
            char_start_in_section = text.find(group_text, offset)
            if char_start_in_section == -1:
                char_start_in_section = offset
            char_start = full_text_offset + char_start_in_section
            char_end = char_start + len(group_text)
            offset = char_start_in_section + len(group_text)

            # Enrich metadata with section label
            meta = dict(record.metadata)
            meta["section"] = section_label

            chunks.append(
                ChunkRecord(
                    chunk_id=f"{record.global_id}:{section_label}:chunk:{start_n + n}",
                    parent_global_id=record.global_id,
                    dataset=record.dataset,
                    split=record.split,
                    text=group_text,
                    char_start=max(0, char_start),
                    char_end=char_end,
                    modality=record.modality,
                    image_path=record.image_path,
                    metadata=meta,
                )
            )
        
        return chunks
