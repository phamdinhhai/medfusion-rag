"""Sentence-level negation detection for clinical findings.

This lightweight detector handles common English and Vietnamese radiology
negations without requiring external NLP models. It is intentionally conservative:
when a finding term occurs in the scope of a negation marker, the finding is
considered negated and should not support a positive clinical claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class NegationHit:
    term: str
    sentence: str
    marker: str
    direction: str


class NegationDetector:
    PRE_NEGATION_MARKERS = (
        "no", "without", "negative for", "no evidence of", "no evidence for",
        "not seen", "not identified", "not demonstrated", "absent",
        "free of", "clear of", "exclude", "rule out",
        # Vietnamese
        "không", "không có", "không thấy", "chưa thấy", "không ghi nhận",
        "loại trừ", "không bằng chứng",
    )
    POST_NEGATION_MARKERS = (
        "is absent", "are absent", "is not seen", "is not identified",
        "are not seen", "are not identified", "not present", "is excluded",
        # Vietnamese
        "không hiện diện", "không được thấy", "không ghi nhận",
    )
    UNCERTAIN_MARKERS = (
        "cannot exclude", "difficult to exclude", "may represent", "could represent",
        "possible", "questionable", "suggests", "suggestive of", "compatible with",
        "có thể", "nghi ngờ", "gợi ý", "phù hợp với",
    )

    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

    def split_sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return []
        return [s.strip() for s in self.SENTENCE_SPLIT_RE.split(text) if s.strip()]

    def is_negated(self, text: str, term: str) -> bool:
        return self.find_negation(text, term) is not None

    def find_negation(self, text: str, term: str) -> NegationHit | None:
        term_l = term.lower()
        for sent in self.split_sentences(text.lower()):
            if term_l not in sent:
                continue
            term_positions = [m.start() for m in re.finditer(re.escape(term_l), sent)]
            for pos in term_positions:
                before = sent[max(0, pos - 120):pos]
                after = sent[pos: pos + len(term_l) + 80]
                for marker in self.PRE_NEGATION_MARKERS:
                    # marker must be close before the finding term and not be part of
                    # uncertainty phrases such as "cannot exclude".
                    if marker in before and not self._uncertainty_overrides(before):
                        return NegationHit(term=term, sentence=sent, marker=marker, direction="pre")
                for marker in self.POST_NEGATION_MARKERS:
                    if marker in after:
                        return NegationHit(term=term, sentence=sent, marker=marker, direction="post")
        return None

    def is_uncertain(self, text: str, term: str | None = None) -> bool:
        text_l = (text or "").lower()
        if term and term.lower() not in text_l:
            return False
        return any(marker in text_l for marker in self.UNCERTAIN_MARKERS)

    def _uncertainty_overrides(self, context: str) -> bool:
        return any(marker in context for marker in ("cannot exclude", "difficult to exclude", "không loại trừ"))
