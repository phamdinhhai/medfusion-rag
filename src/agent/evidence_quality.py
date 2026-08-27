"""Evidence quality analysis for medical RAG candidates.

This module centralizes query-aware clinical heuristics so retrieval, agent
routing, and synthesis do not each grow their own one-off rules. It is designed
as a lightweight guardrail over retrieved similar cases, not as a diagnostic
image model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import config
from src.schema import CandidateItem
from src.agent.negation_detector import NegationDetector


@dataclass
class QueryClinicalProfile:
    query: str
    anatomy: str = "unknown"
    requested_findings: set[str] = field(default_factory=set)
    is_personal_image_query: bool = False
    is_chest_context: bool = False
    is_trauma_context: bool = False


@dataclass
class EvidenceAnnotation:
    candidate: CandidateItem
    findings: set[str]
    negated_findings: set[str]
    anatomy_match: bool
    noisy: bool
    conflict: bool
    adjusted_score: float
    notes: list[str] = field(default_factory=list)


@dataclass
class EvidenceQualityResult:
    profile: QueryClinicalProfile
    candidates: list[CandidateItem]
    annotations: list[EvidenceAnnotation]
    confidence_hint: str
    warnings: list[str]
    most_supported_findings: list[str]
    conflicting_findings: list[str]
    summary: str


class EvidenceQualityAnalyzer:
    """Query-aware evidence scoring and confidence calibration."""

    FINDING_TERMS: dict[str, tuple[str, ...]] = {
        "pneumonia_or_consolidation": (
            # Core terms
            "pneumonia", "consolidation", "airspace opacity", "opacity", "infiltrate",
            "air bronchogram", "air bronchograms",
            # Subtypes
            "lobar pneumonia", "bronchopneumonia", "aspiration pneumonia",
            "aspiration", "bacterial pneumonia", "viral pneumonia",
            "community-acquired pneumonia", "cap pneumonia",
            "covid", "covid-19", "sars-cov", "ground glass opacity", "ground-glass opacity",
            "ggo", "airspace disease", "alveolar opacity", "patchy opacity",
            "bibasilar opacities", "bibasilar infiltrates", "right lower lobe opacity",
            "left lower lobe opacity", "right upper lobe opacity",
            # Vietnamese
            "viêm phổi", "đông đặc", "thâm nhiễm",
        ),
        "pleural_effusion": (
            "pleural effusion", "pleural effusions", "pleural fluid",
            "hydrothorax", "hemothorax", "pyothorax", "empyema",
            "exudate", "transudate", "bilateral effusion", "unilateral effusion",
            "blunting of costophrenic", "blunting costophrenic", "costophrenic angle",
            "small effusion", "large effusion", "moderate effusion",
            "left pleural", "right pleural",
            # Vietnamese
            "dịch màng phổi", "tràn dịch màng phổi",
        ),
        "pneumothorax": (
            "pneumothorax", "pneumothoraces",
            "tension pneumothorax", "small pneumothorax", "large pneumothorax",
            "apical pneumothorax", "visceral pleural line",
            # Vietnamese
            "tràn khí màng phổi", "khí màng phổi",
        ),
        "atelectasis": (
            "atelectasis", "atelectatic", "subsegmental atelectasis",
            "linear atelectasis", "plate-like atelectasis", "discoid atelectasis",
            "bibasilar atelectasis", "basilar atelectasis", "collapse",
            "lobar collapse", "compressive atelectasis",
            # Vietnamese
            "xẹp phổi", "xẹp", "vùng xẹp",
        ),
        "pulmonary_edema": (
            "pulmonary edema", "interstitial edema", "edema",
            "pulmonary vascular congestion", "vascular congestion",
            "cephalization", "kerley lines", "kerley b lines",
            "peribronchial cuffing", "bat wing appearance",
            "perihilar haziness", "interstitial markings",
            # Vietnamese
            "phù phổi", "phù nề", "sung huyết phổi",
        ),
        "cardiomegaly": (
            "cardiomegaly", "enlarged heart", "enlarged cardiac",
            "cardiac enlargement", "increased cardiac silhouette",
            "cardiothoracic ratio", "ctr", "prominent cardiac",
            # Deliberate exclusion: "heart size" alone is ambiguous (can be normal)
            # Vietnamese
            "tim to", "tim lớn", "bóng tim lớn",
        ),
        "fracture_or_trauma": (
            "fracture", "fractured", "fractures",
            "clavicle", "clavicular", "shoulder", "glenoid", "glenohumeral",
            "humeral head", "humerus", "femur", "tibia", "fibula",
            "radius", "ulna", "patella", "pelvis", "acetabulum",
            "rib fracture", "rib fractures", "multiple rib fractures",
            "comminuted fracture", "displaced fracture", "non-displaced fracture",
            "greenstick fracture", "stress fracture", "pathological fracture",
            "trauma", "traumatic", "injury",
            # Vietnamese
            "gãy xương", "gãy", "xương đòn", "xương cánh tay", "xương đùi",
        ),
        "mass_or_nodule": (
            "mass", "nodule", "tumor", "tumour", "lesion",
            "mass lesion", "lung nodule", "pulmonary nodule",
            "cavitary lesion", "cavitation", "coin lesion",
            "solitary pulmonary nodule", "spn", "lung mass",
            "mediastinal mass", "hilar mass", "pleural mass",
            "soft tissue mass", "bone lesion", "lytic lesion",
            "metastasis", "metastases", "metastatic",
            # Vietnamese
            "u phổi", "nốt", "khối u",
        ),
        "normal_or_no_acute": (
            "no acute", "normal", "clear lungs", "unremarkable",
            "no acute cardiopulmonary", "no acute findings",
            "no significant abnormality", "within normal limits",
            "heart size is normal", "lungs are clear",
            "no pleural effusion", "no pneumothorax",
            # Vietnamese
            "không thấy", "bình thường", "không có bất thường",
        ),
        # ── New finding groups ──────────────────────────────────────────────
        "aortic_pathology": (
            "aortic aneurysm", "aortic dissection", "aortic enlargement",
            "widened mediastinum", "mediastinal widening", "aortic dilatation",
            "thoracic aorta", "abdominal aorta", "aortic arch",
            "bệnh lý động mạch chủ", "động mạch chủ",
        ),
        "pericardial_effusion": (
            "pericardial effusion", "pericardial fluid", "cardiac tamponade",
            "pericarditis", "pericardial thickening",
            "tràn dịch màng ngoài tim", "màng ngoài tim",
        ),
        "airway_obstruction": (
            "airway obstruction", "tracheal deviation", "tracheal shift",
            "foreign body", "tracheal narrowing", "bronchial obstruction",
            "hilar lymphadenopathy", "hilar adenopathy", "mediastinal adenopathy",
            "tắc nghẽn đường thở", "lệch khí quản", "hạch",
        ),
        "lung_collapse": (
            "lung collapse", "lobar collapse", "complete collapse",
            "white-out", "white out", "total opacification",
            "absent lung marking", "absent lung markings",
            "xẹp phổi hoàn toàn", "mất thông khí phổi",
        ),
    }
    EXPLICIT_CHEST_TERMS = (
        "chest", "cxr", "lung", "lungs", "phổi", "ngực",
    )
    GENERIC_IMAGE_QUERY_TERMS = (
        "xray", "x-ray", "x ray", "radiograph", "body", "problem", "wrong", "image", "film",
        "x-quang", "x quang", "ảnh", "hình", "phim",
    )
    BONE_TERMS = ("fracture", "clavicle", "shoulder", "bone", "humeral", "glenoid", "trauma")
    LIMB_OR_NONCHEST_TERMS = (
        "femur", "humerus", "tibia", "fibula", "radius", "ulna", "hip", "knee",
        "elbow", "wrist", "ankle", "left femur", "right humerus", "long bone",
        "xương đùi", "xương cánh tay",
    )

    def analyze_query(self, query: str, modality_hint: str = "text") -> QueryClinicalProfile:
        q = query.lower()
        requested = self._extract_findings(q)
        is_chest = any(term in q for term in self.EXPLICIT_CHEST_TERMS) or bool(
            requested & {
                "pneumonia_or_consolidation", "pleural_effusion", "pneumothorax",
                "atelectasis", "pulmonary_edema", "cardiomegaly", "mass_or_nodule",
                "aortic_pathology", "pericardial_effusion", "airway_obstruction", "lung_collapse",
            }
        )
        is_trauma = bool(requested & {"fracture_or_trauma"}) or any(term in q for term in self.BONE_TERMS)
        personal = modality_hint in {"image", "both"} and any(
            term in q for term in ("my", "me", "i ", "tôi", "của tôi", "bị", *self.GENERIC_IMAGE_QUERY_TERMS)
        )
        anatomy = "chest" if is_chest and not is_trauma else ("bone" if is_trauma else "unknown")
        return QueryClinicalProfile(
            query=query,
            anatomy=anatomy,
            requested_findings=requested,
            is_personal_image_query=personal,
            is_chest_context=is_chest,
            is_trauma_context=is_trauma,
        )

    def rerank_and_filter(
        self,
        query: str,
        candidates: list[CandidateItem],
        modality_hint: str = "text",
        top_k: int | None = None,
    ) -> EvidenceQualityResult:
        top_k = top_k or config.RETRIEVAL_TOP_K_FINAL
        profile = self.analyze_query(query, modality_hint)
        annotations = [self.annotate_candidate(c, profile) for c in candidates]
        annotations.sort(key=lambda a: a.adjusted_score, reverse=True)

        filtered = [a for a in annotations if not self._should_drop(a, profile)]
        if not filtered:
            filtered = annotations
        selected_annotations = filtered[:top_k]
        selected = [a.candidate for a in selected_annotations]
        confidence, warnings, supported, conflicts = self.assess_confidence(selected_annotations, profile)
        summary = self.format_summary(profile, supported, conflicts, confidence, warnings)
        return EvidenceQualityResult(
            profile=profile,
            candidates=selected,
            annotations=selected_annotations,
            confidence_hint=confidence,
            warnings=warnings,
            most_supported_findings=supported,
            conflicting_findings=conflicts,
            summary=summary,
        )

    def annotate_candidate(self, candidate: CandidateItem, profile: QueryClinicalProfile) -> EvidenceAnnotation:
        text = (candidate.text_snippet or "").lower()
        findings = self._extract_findings(text)
        negated_findings = self._extract_negated_findings(text)
        score = float(candidate.score)
        notes: list[str] = []

        chest_finding_terms = {
            "pneumonia_or_consolidation", "pleural_effusion", "pneumothorax",
            "atelectasis", "pulmonary_edema", "cardiomegaly", "mass_or_nodule",
            "aortic_pathology", "pericardial_effusion", "airway_obstruction", "lung_collapse",
        }
        chest_evidence = any(t in text for t in ("chest", "lung", "lungs", "cxr", "radiograph", "phổi", "ngực")) or bool(findings & chest_finding_terms)
        limb_or_nonchest_evidence = any(t in text for t in self.LIMB_OR_NONCHEST_TERMS)
        bone_evidence = bool(findings & {"fracture_or_trauma"}) or limb_or_nonchest_evidence
        anatomy_match = True
        noisy = False
        conflict = False

        if profile.anatomy == "chest":
            anatomy_match = chest_evidence and not limb_or_nonchest_evidence
            if (bone_evidence or limb_or_nonchest_evidence) and not profile.is_trauma_context:
                noisy = True
                score -= 0.35 if limb_or_nonchest_evidence else 0.22
                notes.append("non_chest_or_bone_noise_for_chest_query")
            if chest_evidence and not limb_or_nonchest_evidence:
                score += 0.06
        elif profile.anatomy == "bone":
            anatomy_match = bone_evidence or any(t in text for t in self.BONE_TERMS)
            if bone_evidence:
                score += 0.10

        if profile.requested_findings:
            positive_overlap = findings & profile.requested_findings
            negated_overlap = negated_findings & profile.requested_findings
            if positive_overlap:
                score += 0.24 * len(positive_overlap)
                notes.append("requested_finding_positive_match")
            if negated_overlap and not positive_overlap:
                score -= 0.18 * len(negated_overlap)
                conflict = True
                notes.append("requested_finding_negated_in_evidence")
            elif negated_overlap:
                score -= 0.06 * len(negated_overlap)
                notes.append("mixed_positive_and_negated_requested_finding")
            if not positive_overlap and not negated_overlap and findings:
                # Explicit finding questions should prioritize the requested finding
                # over other plausible chest findings from similar cases.
                conflict = True
                score -= 0.10
                notes.append("finding_differs_from_query")
        else:
            if profile.is_chest_context and findings & {
                "pneumonia_or_consolidation", "pleural_effusion", "pneumothorax",
                "atelectasis", "pulmonary_edema", "cardiomegaly", "mass_or_nodule",
                "aortic_pathology", "pericardial_effusion", "airway_obstruction", "lung_collapse",
            }:
                score += 0.04

        clone = candidate.model_copy(deep=True)
        clone.score = score
        return EvidenceAnnotation(
            candidate=clone,
            findings=findings,
            negated_findings=negated_findings,
            anatomy_match=anatomy_match,
            noisy=noisy,
            conflict=conflict,
            adjusted_score=score,
            notes=notes,
        )

    def assess_confidence(
        self,
        annotations: list[EvidenceAnnotation],
        profile: QueryClinicalProfile,
    ) -> tuple[str, list[str], list[str], list[str]]:
        warnings: list[str] = []
        counts: dict[str, int] = {}
        for ann in annotations:
            for finding in ann.findings:
                counts[finding] = counts.get(finding, 0) + 1

        supported = [k for k, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)]
        conflicts: list[str] = []
        if profile.requested_findings:
            conflicts = [f for f in supported if f not in profile.requested_findings]
        elif len(supported) >= 3:
            conflicts = supported[2:]

        negated_requested_counts: dict[str, int] = {}
        for ann in annotations:
            for finding in ann.negated_findings & profile.requested_findings:
                negated_requested_counts[finding] = negated_requested_counts.get(finding, 0) + 1
        negated_requested = [k for k, _ in sorted(negated_requested_counts.items(), key=lambda kv: kv[1], reverse=True)]
        positive_requested_count = sum(1 for a in annotations if a.findings & profile.requested_findings)
        negative_requested_count = sum(1 for a in annotations if a.negated_findings & profile.requested_findings)

        noisy_count = sum(1 for a in annotations if a.noisy)
        conflict_count = sum(1 for a in annotations if a.conflict)
        anatomy_match_count = sum(1 for a in annotations if a.anatomy_match)
        if noisy_count:
            warnings.append(f"noisy_anatomy_evidence={noisy_count}")
        if negated_requested:
            warnings.append("negated_requested_finding_evidence=" + ",".join(negated_requested))
        if profile.requested_findings and negative_requested_count > positive_requested_count:
            warnings.append(
                f"negative_evidence_outweighs_positive={negative_requested_count}>{positive_requested_count}"
            )
        if profile.anatomy == "chest" and anatomy_match_count == 0:
            warnings.append("no_chest_anatomy_evidence")
        if conflict_count or conflicts:
            warnings.append("mixed_or_conflicting_findings")

        if not annotations:
            return "low", ["no_evidence"], [], []
        if profile.requested_findings and negative_requested_count > positive_requested_count:
            return "low", warnings, supported[:2], conflicts
        if profile.anatomy == "chest" and anatomy_match_count == 0:
            return "low", warnings, supported[:2], conflicts
        if noisy_count >= 1 and len(annotations) <= 3:
            return "low", warnings, supported[:2], conflicts
        if profile.is_personal_image_query:
            return ("low" if conflicts or conflict_count or noisy_count else "medium"), warnings, supported[:2], conflicts
        if conflicts and len(conflicts) >= 2:
            return "low", warnings, supported[:2], conflicts
        return "medium", warnings, supported[:2], conflicts

    def format_summary(
        self,
        profile: QueryClinicalProfile,
        supported: list[str],
        conflicts: list[str],
        confidence: str,
        warnings: list[str],
    ) -> str:
        parts = [
            f"profile_anatomy={profile.anatomy}",
            f"requested_findings={','.join(sorted(profile.requested_findings)) or 'none'}",
            f"most_supported_findings={','.join(supported) or 'none'}",
            f"conflicting_findings={','.join(conflicts) or 'none'}",
            f"confidence_hint={confidence}",
        ]
        if profile.is_personal_image_query:
            parts.append("personal_image_query=true")
        if warnings:
            parts.append("warnings=" + ";".join(warnings))
        return " | ".join(parts)

    _negation = NegationDetector()

    def _extract_findings(self, text: str, negation_aware: bool = True) -> set[str]:
        found: set[str] = set()
        for finding, terms in self.FINDING_TERMS.items():
            matched_terms = [term for term in terms if term in text]
            if not matched_terms:
                continue
            if negation_aware and finding != "normal_or_no_acute":
                # Only count as positive if at least one matched term is NOT negated
                if any(not self._negation.is_negated(text, term) for term in matched_terms):
                    found.add(finding)
            else:
                found.add(finding)
        return found

    def _extract_negated_findings(self, text: str) -> set[str]:
        negated: set[str] = set()
        for finding, terms in self.FINDING_TERMS.items():
            if finding == "normal_or_no_acute":
                continue
            matched_terms = [term for term in terms if term in text]
            if matched_terms and all(self._negation.is_negated(text, term) for term in matched_terms):
                negated.add(finding)
        return negated

    @staticmethod
    def _should_drop(annotation: EvidenceAnnotation, profile: QueryClinicalProfile) -> bool:
        if annotation.noisy and profile.anatomy == "chest" and not profile.is_trauma_context:
            return True
        return False
