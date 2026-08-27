"""
agent/query_classifier.py — Query modality/intent classifier.

Baseline rule-based classifier. Can be upgraded to few-shot LLM classifier later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ModalityHint = Literal["text", "image", "both"]
Intent = Literal["factual_qa", "image_finding", "comparison", "out_of_domain"]


@dataclass
class QueryClassification:
    modality_hint: ModalityHint
    intent: Intent
    reason: str


class QueryClassifier:
    """Deterministic query classifier for safer medical chatbot routing."""

    IMAGE_TERMS = {
        "image", "x-ray", "xray", "x ray", "scan", "ct", "mri", "radiograph", "radiology",
        "pathology", "histology", "microscopy", "cxr", "chest xray", "chest x-ray", "figure",
        "visual", "shown", "seen", "visible", "lesion", "opacity", "infiltrate", "film",
    }
    MEDICAL_TERMS = {
        "patient", "disease", "diagnosis", "diagnose", "treatment", "symptom", "symptoms",
        "lung", "lungs", "heart", "body", "tumor", "cancer", "therapy", "drug", "syndrome",
        "clinical", "finding", "findings", "impression", "pneumonia", "cap", "edema", "effusion",
        "fracture", "infection", "mass", "nodule", "biopsy", "pathologic", "radiologic",
        "opacity", "consolidation", "infiltrate", "atelectasis", "pneumothorax", "xray", "x-ray",
    }
    PERSONAL_MEDICAL_TERMS = {"my", "me", "i ", "body", "wrong", "problem", "bị", "tôi", "của tôi"}
    COMPARISON_TERMS = {"compare", "similar", "difference", "different", "versus", "vs", "match", "related"}
    NON_MEDICAL_TERMS = {
        "weather", "stock", "football", "movie", "recipe", "travel", "price", "world cup",
        "fifa", "bitcoin", "restaurant", "hotel", "politics", "election",
    }

    def classify(self, query: str, has_image: bool = False) -> QueryClassification:
        q = query.lower()
        tokens = set(q.replace("?", " ").replace(",", " ").replace(".", " ").split())
        mentions_image = any(t in q for t in self.IMAGE_TERMS)
        mentions_medical = any(t in q for t in self.MEDICAL_TERMS)
        mentions_comparison = any(t in q for t in self.COMPARISON_TERMS)
        mentions_non_medical = any(t in q for t in self.NON_MEDICAL_TERMS) or bool(tokens & self.NON_MEDICAL_TERMS)
        personal_medical = has_image and any(t in q for t in self.PERSONAL_MEDICAL_TERMS)

        if mentions_non_medical and not has_image and not mentions_medical and not mentions_image:
            return QueryClassification("text", "out_of_domain", "rule_based_ood_non_medical")

        if has_image and query.strip():
            modality = "both"
        elif has_image:
            modality = "image"
        elif mentions_image:
            modality = "image"
        else:
            modality = "text"

        if mentions_comparison:
            intent = "comparison"
        elif modality in {"image", "both"}:
            intent = "image_finding"
        elif mentions_medical:
            intent = "factual_qa"
        else:
            # Do not treat arbitrary long text as medical QA. This is safer for a real chatbot.
            intent = "out_of_domain"

        reason = "rule_based_v2"
        if personal_medical:
            reason += ":personal_medical_image_query"
        if any(t in q for t in ("chest", "cxr", "lung", "lungs", "ngực", "phổi")):
            reason += ":chest_xray_context"
        return QueryClassification(modality_hint=modality, intent=intent, reason=reason)
