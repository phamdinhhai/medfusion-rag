"""Clinical consistency warnings for co-occurring medical findings.

This rule layer does not diagnose. It adds cautionary warnings when retrieved
findings co-occur in clinically meaningful or potentially urgent combinations.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClinicalConsistencyResult:
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings


class ClinicalConsistencyChecker:
    HIGH_RISK_COMBINATIONS = {
        frozenset({"pneumothorax", "pleural_effusion"}): "possible hydropneumothorax or mixed pleural process",
        frozenset({"cardiomegaly", "pulmonary_edema"}): "pattern may suggest congestive/heart-failure physiology",
        frozenset({"pneumonia_or_consolidation", "pleural_effusion"}): "parapneumonic effusion should be considered",
        frozenset({"fracture_or_trauma", "pneumothorax"}): "traumatic pneumothorax risk if chest trauma context exists",
        frozenset({"aortic_pathology", "pleural_effusion"}): "aortic pathology with effusion can be clinically urgent",
    }

    def check_findings(self, findings: set[str]) -> ClinicalConsistencyResult:
        warnings: list[str] = []
        for combo, message in self.HIGH_RISK_COMBINATIONS.items():
            if combo.issubset(findings):
                warnings.append(message)
        return ClinicalConsistencyResult(warnings=warnings)
