"""Fine-grained sentence extraction for concise clinical evidence snippets."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.agent.evidence_quality import EvidenceQualityAnalyzer


@dataclass(frozen=True)
class EvidenceSentence:
    text: str
    findings: set[str]
    score: float


class SentenceExtractor:
    """Extract the most relevant sentence from a retrieved chunk/report."""

    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

    def __init__(self) -> None:
        self.analyzer = EvidenceQualityAnalyzer()

    def split(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return []
        return [s.strip() for s in self.SENTENCE_SPLIT_RE.split(text) if s.strip()]

    def best_sentence(self, text: str, requested_findings: set[str] | None = None) -> EvidenceSentence | None:
        requested_findings = requested_findings or set()
        best: EvidenceSentence | None = None
        for sentence in self.split(text):
            findings = self.analyzer._extract_findings(sentence.lower())
            score = 0.0
            if findings:
                score += 1.0 + 0.3 * len(findings)
            if requested_findings and findings & requested_findings:
                score += 1.5 * len(findings & requested_findings)
            # Prefer concise sentences that are easier to cite.
            word_count = len(sentence.split())
            if 6 <= word_count <= 35:
                score += 0.25
            elif word_count > 60:
                score -= 0.25
            if best is None or score > best.score:
                best = EvidenceSentence(sentence, findings, score)
        return best

    def compress_snippet(self, text: str, requested_findings: set[str] | None = None, max_chars: int = 320) -> str:
        best = self.best_sentence(text, requested_findings=requested_findings)
        if best and best.score > 0:
            clean = best.text
        else:
            clean = re.sub(r"\s+", " ", text or "").strip()
        if len(clean) > max_chars:
            clean = clean[:max_chars].rstrip() + "..."
        return clean
