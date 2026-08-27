"""
retrieval/concept_filter.py — CUI concept filtering.

Uses ROCO CUI vocabulary as structured medical concept signal. The filter supports:
- explicit CUI extraction from query text, e.g. C0032285
- lightweight term -> CUI expansion from indexed ROCO captions
- candidate filtering/boosting by CUI overlap

This remains deterministic and local; later it can be upgraded to QuickUMLS/scispaCy.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import config
from src.schema import CandidateItem


class ConceptFilter:
    """Simple CUI vocabulary extractor/filter for image candidates."""

    MEDICAL_TERMS = {
        "pneumonia", "consolidation", "effusion", "pleural effusion",
        "pneumothorax", "edema", "pulmonary edema", "atelectasis",
        "cardiomegaly", "opacity", "opacities", "nodule", "nodules",
        "mass", "fracture", "lesion", "tumor", "tumour", "hemorrhage",
        "parotiditis", "cyst", "renal cyst", "infarct", "infarction",
        "stroke", "aneurysm", "metastasis", "lymphoma", "sarcoma",
    }

    def __init__(
        self,
        image_manifest_path: Path | None = None,
        image_meta_path: Path | None = None,
    ):
        self.image_manifest_path = image_manifest_path or config.IMAGE_MANIFEST_PATH
        self.image_meta_path = image_meta_path or config.PIPELINE_OUTPUT_DIR / "indexes" / "image_meta.jsonl"
        self.cui_vocab: set[str] = set()
        self.term_to_cuis: dict[str, set[str]] = defaultdict(set)
        self.cui_to_records: dict[str, list[dict]] = defaultdict(list)
        self.loaded = False

    def load_vocab(self) -> set[str]:
        if self.loaded:
            return self.cui_vocab

        for path in [self.image_manifest_path, self.image_meta_path]:
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    cuis = set(rec.get("cui", []) or [])
                    if not cuis:
                        continue
                    self.cui_vocab.update(cuis)
                    for cui in cuis:
                        self.cui_to_records[cui].append(rec)
                    text = (
                        rec.get("caption_or_qa_text")
                        or rec.get("text")
                        or rec.get("metadata", {}).get("text")
                        or ""
                    ).lower()
                    for term in self.MEDICAL_TERMS:
                        if term in text:
                            self.term_to_cuis[term].update(cuis)

        self.loaded = True
        return self.cui_vocab

    def extract_cuis(self, query_text: str) -> list[str]:
        """Return explicit CUI codes mentioned in query."""
        return sorted(set(re.findall(r"C\d{7}", query_text or "")))

    def expand_query_cuis(self, query_text: str, max_cuis: int = 25) -> list[str]:
        """Expand query terms to likely ROCO CUIs from caption co-occurrence."""
        self.load_vocab()
        explicit = set(self.extract_cuis(query_text))
        q = (query_text or "").lower().replace("-", " ")
        expanded: set[str] = set(explicit)
        for term, cuis in self.term_to_cuis.items():
            if term.replace("-", " ") in q or term in q:
                expanded.update(cuis)
        return sorted(expanded)[:max_cuis]

    def should_filter(self, query_text: str) -> bool:
        return bool(self.expand_query_cuis(query_text))

    @staticmethod
    def candidate_has_cui(candidate: CandidateItem, target_cuis: Iterable[str]) -> bool:
        target = set(target_cuis)
        return bool(target and set(candidate.cui or []) & target)

    def rerank_candidates(
        self,
        query_text: str,
        candidates: list[CandidateItem],
        top_k: int,
        boost: float = 0.050,
        filter_if_enough: bool = True,
    ) -> list[CandidateItem]:
        """Boost/filter candidates with CUI overlap against query-expanded CUIs.

        Filtering is conservative: it only keeps CUI-overlap candidates when enough
        matches exist to fill the requested top-k. Otherwise it only boosts matches.
        """
        explicit_cuis = self.extract_cuis(query_text)
        query_l = (query_text or "").lower()
        # Keep normal disease/image search stable. Term->CUI expansion is only
        # enabled when the query explicitly asks for CUI/concept/ROCO behavior.
        if explicit_cuis:
            target_cuis = explicit_cuis
        elif any(marker in query_l for marker in ("cui", "concept", "roco")):
            target_cuis = self.expand_query_cuis(query_text)
        else:
            target_cuis = []
        if not target_cuis:
            return candidates[:top_k]

        matched: list[CandidateItem] = []
        ranked: list[CandidateItem] = []
        for cand in candidates:
            if self.candidate_has_cui(cand, target_cuis):
                cand.score = float(cand.score) + boost
                matched.append(cand)
            ranked.append(cand)

        if filter_if_enough and len(matched) >= top_k:
            matched.sort(key=lambda c: c.score, reverse=True)
            return matched[:top_k]

        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:top_k]

    def candidates_for_cuis(self, cuis: Iterable[str], top_k: int) -> list[CandidateItem]:
        """Return metadata-grounded image candidates carrying any target CUI."""
        self.load_vocab()
        seen: set[str] = set()
        out: list[CandidateItem] = []
        for cui in cuis:
            for rec in self.cui_to_records.get(cui, []):
                gid = rec.get("global_id") or rec.get("parent_global_id")
                if not gid or gid in seen:
                    continue
                seen.add(gid)
                out.append(CandidateItem(
                    global_id=gid,
                    dataset=rec.get("dataset", "roco"),
                    score=1.0,
                    text_snippet=rec.get("caption_or_qa_text") or rec.get("text"),
                    image_path=rec.get("image_path"),
                    cui=rec.get("cui", []) or [],
                ))
                if len(out) >= top_k:
                    return out
        return out
