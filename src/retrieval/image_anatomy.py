"""Heuristic anatomy classifier for retrieved medical images/captions.

This baseline does not inspect pixels with a trained diagnostic model. It uses
available metadata/captions/report snippets to estimate broad anatomy so the RAG
pipeline can avoid obvious chest-vs-limb mismatches while remaining local-first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.schema import CandidateItem


@dataclass
class ImageAnatomyPrediction:
    anatomy: str = "unknown"
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)


class ImageAnatomyClassifier:
    CHEST_TERMS = (
        "chest", "cxr", "lung", "lungs", "cardiac", "pleural", "pneumonia",
        "pneumothorax", "atelectasis", "pulmonary", "mediastinum", "ngực", "phổi",
    )
    BONE_TERMS = (
        "femur", "humerus", "tibia", "fibula", "radius", "ulna", "clavicle",
        "shoulder", "hip", "knee", "elbow", "wrist", "ankle", "fracture", "bone",
        "xương", "gãy",
    )
    PATHOLOGY_TERMS = ("histology", "pathology", "microscopy", "stain", "biopsy")

    def predict_from_candidate(self, candidate: CandidateItem) -> ImageAnatomyPrediction:
        text_parts = [candidate.text_snippet or "", candidate.global_id]
        if candidate.image_path:
            text_parts.append(Path(candidate.image_path).as_posix())
        text = " ".join(text_parts).lower()
        return self.predict_from_text(text)

    def predict_from_text(self, text: str) -> ImageAnatomyPrediction:
        text_l = text.lower()
        evidence: list[str] = []
        chest_hits = [t for t in self.CHEST_TERMS if t in text_l]
        bone_hits = [t for t in self.BONE_TERMS if t in text_l]
        pathology_hits = [t for t in self.PATHOLOGY_TERMS if t in text_l]

        scores = {
            "chest": len(chest_hits),
            "bone": len(bone_hits),
            "pathology": len(pathology_hits),
        }
        best = max(scores, key=scores.get)
        best_score = scores[best]
        if best_score == 0:
            return ImageAnatomyPrediction("unknown", 0.0, [])

        if best == "chest":
            evidence = chest_hits[:5]
        elif best == "bone":
            evidence = bone_hits[:5]
        else:
            evidence = pathology_hits[:5]

        # Penalize ambiguous chest+bone captions, common with clavicle/shoulder CXR-like images.
        ambiguity = sum(1 for k, v in scores.items() if k != best and v > 0)
        confidence = min(0.95, 0.45 + 0.12 * best_score - 0.12 * ambiguity)
        return ImageAnatomyPrediction(best, max(0.15, confidence), evidence)

    def annotate_candidate(self, candidate: CandidateItem) -> CandidateItem:
        clone = candidate.model_copy(deep=True)
        pred = self.predict_from_candidate(candidate)
        metadata = dict(getattr(clone, "metadata", {}) or {}) if hasattr(clone, "metadata") else {}
        # CandidateItem currently has no metadata field; append a compact note to snippet
        # for downstream evidence-quality rules without changing persisted indexes.
        note = f"Image anatomy estimate: {pred.anatomy} confidence={pred.confidence:.2f} evidence={','.join(pred.evidence) or 'none'}"
        snippet = clone.text_snippet or ""
        if "Image anatomy estimate:" not in snippet:
            clone.text_snippet = f"{note}\n{snippet}".strip()
        return clone
