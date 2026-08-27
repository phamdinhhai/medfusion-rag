"""Finding/anatomy-level image retrieval evaluation.

This complements exact image ID Recall@5 with clinically meaningful overlap
metrics derived from query and retrieved captions/reports.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.retrieval.image_anatomy import ImageAnatomyClassifier
from src.retrieval.image_retriever import ImageRetriever

REPORT_PATH = config.REPORTS_DIR / "m2_image_finding_eval.json"


def load_eval_cases() -> list[dict]:
    path = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
    if not path.exists():
        path = config.EVAL_CASES_FINAL
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config.ensure_dirs()
    analyzer = EvidenceQualityAnalyzer()
    anatomy = ImageAnatomyClassifier()
    retriever = ImageRetriever(use_faiss=True)
    cases = [c for c in load_eval_cases() if c.get("modality") == "image"][:80]
    rows = []
    for i, case in enumerate(cases):
        query = case.get("query") or case.get("question") or ""
        profile = analyzer.analyze_query(query, "image")
        result = retriever.search_by_text(query, top_k=config.RETRIEVAL_TOP_K_FINAL)
        query_findings = profile.requested_findings
        top_findings = []
        anatomy_hits = []
        finding_hits = []
        for cand in result.candidates:
            text = cand.text_snippet or ""
            cand_findings = analyzer._extract_findings(text.lower())
            pred = anatomy.predict_from_candidate(cand)
            top_findings.append(sorted(cand_findings))
            anatomy_hits.append(profile.anatomy == "unknown" or pred.anatomy == profile.anatomy)
            finding_hits.append(not query_findings or bool(cand_findings & query_findings))
        rows.append({
            "case_index": i,
            "dataset": case.get("dataset") or case.get("dataset_hint"),
            "query": query,
            "query_anatomy": profile.anatomy,
            "query_findings": sorted(query_findings),
            "retrieved_ids": [c.global_id for c in result.candidates],
            "top_findings": top_findings,
            "anatomy_match@5": any(anatomy_hits),
            "finding_overlap@5": any(finding_hits),
        })
    total = max(1, len(rows))
    chest_rows = [r for r in rows if r["query_anatomy"] == "chest"]
    bone_rows = [r for r in rows if r["query_anatomy"] == "bone"]
    known_rows = [r for r in rows if r["query_anatomy"] != "unknown"]
    report = {
        "suite": "m2_image_finding_eval",
        "case_count": len(rows),
        "metrics": {
            "anatomy_match@5_overall": sum(r["anatomy_match@5"] for r in rows) / total,
            "anatomy_match@5_known_only": sum(r["anatomy_match@5"] for r in known_rows) / max(1, len(known_rows)) if known_rows else None,
            "anatomy_match@5_chest_only": sum(r["anatomy_match@5"] for r in chest_rows) / max(1, len(chest_rows)) if chest_rows else None,
            "anatomy_match@5_bone_only": sum(r["anatomy_match@5"] for r in bone_rows) / max(1, len(bone_rows)) if bone_rows else None,
            "finding_overlap@5": sum(r["finding_overlap@5"] for r in rows) / total,
            "unknown_anatomy_rate": sum(1 for r in rows if r["query_anatomy"] == "unknown") / total,
        },
        "note": "Finding/anatomy overlap complements exact image-ID metrics; it is heuristic and not expert-labeled. anatomy_match@5_known_only excludes queries with unknown anatomy to avoid metric inflation.",
        "cases": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
