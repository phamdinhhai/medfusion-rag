"""
retrieval/fine_grained_text.py — Fine-grained text candidate reranking.

Targets PROJECT_GUIDE fine-grained requirements:
- prefer exact sentence/chunk evidence over broad document-level context,
- boost organ/finding matches for MIMIC-CXR style adversarial queries,
- penalize chunks that mention negated target findings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.schema import CandidateItem


@dataclass(frozen=True)
class QuerySignals:
    anatomy: set[str]
    findings: set[str]
    negated_findings: set[str]


class FineGrainedTextReranker:
    ANATOMY_TERMS = {
        "heart", "cardiac", "cardiomediastinal", "mediastinum", "lung", "lungs",
        "pleura", "pleural", "diaphragm", "hilar", "hilum", "rib", "ribs",
        "spine", "abdomen", "renal", "kidney", "liver", "brain", "skull",
    }
    FINDING_TERMS = {
        "pneumonia", "consolidation", "opacity", "opacities", "effusion",
        "pleural effusion", "pneumothorax", "edema", "atelectasis", "cardiomegaly",
        "nodule", "mass", "fracture", "lesion", "hemorrhage", "infarct",
        "infarction", "cyst", "tumor", "tumour", "metastasis",
    }
    NEGATION_RE = re.compile(r"\b(no|without|absent|negative for|clear of|free of)\b[^.]{{0,80}}\b({term})\b")

    def extract_signals(self, query: str) -> QuerySignals:
        q = (query or "").lower()
        anatomy = {t for t in self.ANATOMY_TERMS if t in q}
        findings = {t for t in self.FINDING_TERMS if t in q}
        negated = {t for t in findings if self._is_negated(q, t)}
        return QuerySignals(anatomy=anatomy, findings=findings, negated_findings=negated)

    def rerank(self, query: str, candidates: list[CandidateItem], top_k: int) -> list[CandidateItem]:
        signals = self.extract_signals(query)
        if not signals.anatomy and not signals.findings:
            return candidates[:top_k]

        ranked: list[tuple[float, CandidateItem]] = []
        for cand in candidates:
            text = (cand.text_snippet or "").lower()
            score = float(cand.score)
            score += 0.035 * sum(1 for term in signals.anatomy if term in text)
            score += 0.055 * sum(1 for term in signals.findings if term in text)
            score -= 0.070 * sum(1 for term in signals.findings if self._is_negated(text, term) and term not in signals.negated_findings)

            # Prefer concise chunks as fine-grained evidence, not whole reports.
            word_count = len(text.split())
            if word_count <= 90:
                score += 0.020
            elif word_count > 220:
                score -= 0.030

            # MIMIC-CXR chunks with char spans are usually better fine-grained evidence.
            if cand.chunk_id and cand.char_start is not None and cand.char_end is not None:
                score += 0.015

            clone = cand.model_copy(deep=True)
            clone.score = score
            ranked.append((score, clone))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in ranked[:top_k]]

    @classmethod
    def _is_negated(cls, text: str, term: str) -> bool:
        pattern = re.compile(cls.NEGATION_RE.pattern.format(term=re.escape(term)))
        return bool(pattern.search(text or ""))
