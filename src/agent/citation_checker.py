"""
agent/citation_checker.py — Lightweight post-generation citation guardrail.

Checks that bracket references used by the LLM answer are within the allowed
citation range. This complements CitationBinder, which binds citation objects
from retrieved candidates only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class CitationCheckResult:
    ok: bool
    used_refs: list[int] = field(default_factory=list)
    invalid_refs: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class CitationChecker:
    REF_RE = re.compile(r"\[(\d+)\]")

    def check_answer(self, answer: str, allowed_refs: set[int]) -> CitationCheckResult:
        used = sorted({int(x) for x in self.REF_RE.findall(answer or "")})
        invalid = [ref for ref in used if ref not in allowed_refs]
        warnings: list[str] = []
        if not used and allowed_refs:
            warnings.append("LLM answer did not include bracket citations.")
        if invalid:
            warnings.append(f"LLM answer used invalid citation refs: {invalid}")
        return CitationCheckResult(ok=not invalid, used_refs=used, invalid_refs=invalid, warnings=warnings)

    def remove_invalid_refs(self, answer: str, invalid_refs: list[int]) -> str:
        cleaned = answer
        for ref in invalid_refs:
            cleaned = cleaned.replace(f"[{ref}]", "")
        return cleaned.strip()
