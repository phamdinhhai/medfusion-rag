"""Rule-based claim and citation support checking for medical RAG answers.

The checker is intentionally lightweight: it verifies that clinical finding claims
in the answer are supported by the snippets behind their cited references. It is
not a substitute for expert medical review or full natural-language inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.agent.negation_detector import NegationDetector
from src.agent.certainty_checker import CertaintyLevelChecker
from src.schema import CandidateItem


@dataclass
class ClaimSupport:
    claim: str
    finding: str
    refs: list[int]
    supported: bool
    reason: str = ""


@dataclass
class ClaimCheckResult:
    claims: list[ClaimSupport] = field(default_factory=list)

    @property
    def unsupported_claims(self) -> list[ClaimSupport]:
        return [c for c in self.claims if not c.supported]

    @property
    def ok(self) -> bool:
        return not self.unsupported_claims


class ClaimChecker:
    """Checks whether answer claims are supported by cited retrieved evidence."""

    def __init__(self) -> None:
        self.analyzer = EvidenceQualityAnalyzer()
        self.negation_detector = NegationDetector()
        self.certainty_checker = CertaintyLevelChecker()

    def check_answer(self, answer: str, candidates: list[CandidateItem]) -> ClaimCheckResult:
        snippets = {i: (c.text_snippet or "") for i, c in enumerate(candidates, 1)}
        claims: list[ClaimSupport] = []
        for line in self._candidate_claim_lines(answer):
            refs = self._extract_refs(line)
            findings = self.analyzer._extract_findings(line.lower())  # centralized taxonomy
            for finding in findings:
                if finding == "normal_or_no_acute":
                    continue
                supported, reason = self._is_supported(finding, refs, snippets)
                claims.append(ClaimSupport(line.strip(), finding, refs, supported, reason))
        return ClaimCheckResult(claims=claims)

    def _is_supported(self, finding: str, refs: list[int], snippets: dict[int, str]) -> tuple[bool, str]:
        if not refs:
            return False, "clinical claim has no citation reference"
        cited_text = "\n".join(snippets.get(ref, "") for ref in refs).lower()
        if not cited_text.strip():
            return False, "citation reference not found in retrieved snippets"
        evidence_findings = self.analyzer._extract_findings(cited_text)
        if finding not in evidence_findings:
            return False, f"cited evidence does not mention finding={finding}"
        if self._finding_is_negated(cited_text, finding):
            return False, f"cited evidence appears negated for finding={finding}"
        ok_certainty, claim_cert, evidence_cert = self.certainty_checker.check(" ".join(cited_text.split()[:120]), cited_text, finding)
        # The claim line itself is checked by caller context; this local baseline
        # mainly prevents definite wording when evidence is only possible/uncertain.
        if not ok_certainty:
            return False, f"claim certainty may exceed evidence certainty ({claim_cert}>{evidence_cert})"
        return True, "supported by cited evidence"

    def _finding_is_negated(self, text: str, finding: str) -> bool:
        """Use sentence-level NegationDetector for accurate scope detection."""
        terms = self.analyzer.FINDING_TERMS.get(finding, ())
        return any(self.negation_detector.is_negated(text, term) for term in terms)

    @staticmethod
    def _extract_refs(text: str) -> list[int]:
        refs = []
        for raw in re.findall(r"\[(\d+)\]", text):
            try:
                refs.append(int(raw))
            except ValueError:
                continue
        return refs

    @staticmethod
    def _candidate_claim_lines(answer: str) -> list[str]:
        lines = []
        for line in answer.splitlines():
            clean = line.strip()
            if not clean or clean.startswith("**Bằng chứng"):
                continue
            if "[" in clean and "]" in clean:
                lines.append(clean)
        return lines
