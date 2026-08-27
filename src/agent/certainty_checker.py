"""Certainty level checker — flags over-certainty in clinical claims vs evidence."""
from __future__ import annotations

from dataclasses import dataclass

from src.agent.negation_detector import NegationDetector


@dataclass
class CertaintyCheckResult:
    overclaimed_findings: list[tuple[str, str, str]]  # (finding, claim_cert, evidence_cert)

    @property
    def ok(self) -> bool:
        return not self.overclaimed_findings


class CertaintyLevelChecker:
    """Checks that answer claim certainty does not exceed evidence certainty."""

    CERTAINTY_LEVELS = ["definite", "probable", "possible", "unknown"]

    DEFINITE_MARKERS = (
        "clearly shows", "definite", "confirmed", "proven", "demonstrates",
        "is seen", "is identified", "is present", "consistent with", "typical of",
        "chắc chắn", "khẳng định", "xác nhận", "rõ ràng",
    )
    PROBABLE_MARKERS = (
        "likely", "probable", "suggestive", "favors", "most consistent with",
        "khả năng", "nhiều khả năng", "gợi ý",
    )
    POSSIBLE_MARKERS = (
        "possible", "cannot exclude", "may represent", "could represent",
        "questionable", "suspected", "consider", "rule out",
        "có thể", "nghi ngờ", "không loại trừ",
    )
    UNCERTAIN_MARKERS = (
        "inadequate", "indeterminate", "not evaluable", "suboptimal",
        "cannot determine", "unclear",
    )

    def _cert_level(self, text: str) -> int:
        """Return certainty level index: 0=definite, 1=probable, 2=possible, 3=unknown."""
        t = text.lower()
        if any(m in t for m in self.DEFINITE_MARKERS):
            return 0
        if any(m in t for m in self.PROBABLE_MARKERS):
            return 1
        if any(m in t for m in self.POSSIBLE_MARKERS):
            return 2
        return 3

    def check(self, answer_line: str, evidence_text: str, finding: str) -> tuple[bool, str, str]:
        """Returns (ok, answer_cert_label, evidence_cert_label)."""
        answer_cert = self._cert_level(answer_line)
        evidence_cert = self._cert_level(evidence_text)
        # Overclaim: answer asserts higher certainty than evidence supports.
        overclaim = answer_cert < evidence_cert
        return (
            not overclaim,
            self.CERTAINTY_LEVELS[answer_cert],
            self.CERTAINTY_LEVELS[evidence_cert],
        )
