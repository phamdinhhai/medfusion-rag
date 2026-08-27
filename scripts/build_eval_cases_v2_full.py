"""
scripts/build_eval_cases_v2_full.py — Build PROJECT_GUIDE-aligned M4 eval set.

Creates eval_data/eval_cases_v2_full.json by combining:
  - existing eval_cases_with_pathvqa.json (275 base + >=30 PathVQA)
  - >=20 synthetic-but-grounded multi-hop cases from MIMIC-CXR/ROCO records
  - >=15 fine-grained adversarial cases from MIMIC-CXR reports

The added cases reference real processed record IDs and image/text global IDs.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config

OUT_PATH = config.EVAL_DATA_DIR / "eval_cases_v2_full.json"
SUMMARY_PATH = config.REPORTS_DIR / "eval_cases_v2_full_summary.json"

FINDINGS = [
    "pneumonia", "pleural effusion", "pneumothorax", "consolidation",
    "cardiomegaly", "edema", "atelectasis", "opacity", "opacities",
    "nodule", "nodules", "fracture", "congestion",
]
NEGATION_RE = re.compile(r"\b(no|without|negative for|no evidence of|no focal|clear of)\b", re.I)


def load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if limit and len(records) >= limit:
                    break
    return records


def global_id(record: dict) -> str:
    return f"{record['dataset']}:{record.get('split', 'main')}:{record['record_id']}"


def image_gold_id(record: dict) -> str:
    return f"{record['dataset']}:{record.get('split', 'main')}:{record['record_id']}"


def text_gold_id(record: dict) -> str:
    return f"{record['dataset']}-text-{record['dataset']}-{record['record_id']}"


def extract_present_findings(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for finding in FINDINGS:
        idx = low.find(finding)
        if idx < 0:
            continue
        window = low[max(0, idx - 45): idx + len(finding) + 10]
        if NEGATION_RE.search(window):
            continue
        hits.append(finding)
    return sorted(set(hits))


def extract_negated_findings(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for finding in FINDINGS:
        idx = low.find(finding)
        if idx < 0:
            continue
        window = low[max(0, idx - 55): idx + len(finding) + 10]
        if NEGATION_RE.search(window):
            hits.append(finding)
    return sorted(set(hits))


def build_multihop_cases(mimic: list[dict], roco: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cases: list[dict] = []

    # MIMIC cases: image/report grounded, requiring image result then report interpretation.
    mimic_candidates = [r for r in mimic if r.get("image_path") and len((r.get("text") or "")) > 80]
    rng.shuffle(mimic_candidates)
    for r in mimic_candidates:
        present = extract_present_findings(r.get("text") or "")
        negated = extract_negated_findings(r.get("text") or "")
        if not present and not negated:
            continue
        target = present[0] if present else negated[0]
        answer = "yes" if present else "no"
        cases.append({
            "case_id": f"mh-mimic-{r['record_id']}",
            "query": f"For this chest X-ray, first retrieve the matching image and then use its linked report to determine whether {target} is described.",
            "gold_image_id": image_gold_id(r),
            "gold_text_id": global_id(r),
            "gold_answer": answer,
            "expected_finding": target,
            "query_language": "en",
            "modality": "both",
            "dataset_hint": "mimic_cxr",
            "dataset": "mimic_cxr",
            "task_type": "multi_hop_image_to_text",
            "requires_tools": ["image_search", "text_search", "citation_bind"],
        })
        if len(cases) >= n:
            return cases

    # ROCO fallback: caption image then cite caption/CUI.
    roco_candidates = [r for r in roco if r.get("image_path") and len((r.get("text") or "")) > 20]
    rng.shuffle(roco_candidates)
    for r in roco_candidates:
        cases.append({
            "case_id": f"mh-roco-{r['record_id']}",
            "query": "Retrieve the relevant medical image and use its caption/concept metadata to summarize the key radiology finding.",
            "gold_image_id": image_gold_id(r),
            "gold_text_id": global_id(r),
            "gold_answer": (r.get("text") or "")[:180],
            "query_language": "en",
            "modality": "both",
            "dataset_hint": "roco",
            "dataset": "roco",
            "task_type": "multi_hop_image_caption_concept",
            "requires_tools": ["image_search", "concept_filter", "citation_bind"],
        })
        if len(cases) >= n:
            break
    return cases


def build_adversarial_cases(mimic: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed + 17)
    cases: list[dict] = []
    candidates = [r for r in mimic if len((r.get("text") or "")) > 80]
    rng.shuffle(candidates)

    for r in candidates:
        text = r.get("text") or ""
        negated = extract_negated_findings(text)
        present = extract_present_findings(text)
        if negated:
            finding = negated[0]
            gold_answer = "no"
            query = f"Fine-grained check: does this report provide positive evidence of {finding}, or is it negated?"
        elif present:
            finding = present[0]
            gold_answer = "yes"
            query = f"Fine-grained check: distinguish true positive from negation. Is {finding} actually present in this report?"
        else:
            continue

        cases.append({
            "case_id": f"adv-mimic-{r['record_id']}-{finding.replace(' ', '_')}",
            "query": query,
            "gold_text_id": global_id(r),
            "gold_image_id": image_gold_id(r),
            "gold_answer": gold_answer,
            "expected_finding": finding,
            "query_language": "en",
            "modality": "text",
            "dataset_hint": "mimic_cxr",
            "dataset": "mimic_cxr",
            "task_type": "fine_grained_adversarial_negation",
            "adversarial_type": "negation_or_finding_confusion",
        })
        if len(cases) >= n:
            break
    return cases


def dedupe_cases(cases: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for c in cases:
        key = (
            c.get("case_id"), c.get("query"), c.get("gold_text_id"),
            c.get("gold_image_id"), c.get("task_type"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def summarize(cases: list[dict]) -> dict:
    by_task: dict[str, int] = {}
    by_dataset: dict[str, int] = {}
    by_modality: dict[str, int] = {}
    for c in cases:
        by_task[c.get("task_type", "unknown")] = by_task.get(c.get("task_type", "unknown"), 0) + 1
        by_dataset[c.get("dataset", "unknown")] = by_dataset.get(c.get("dataset", "unknown"), 0) + 1
        by_modality[c.get("modality", "unknown")] = by_modality.get(c.get("modality", "unknown"), 0) + 1
    return {
        "total_cases": len(cases),
        "by_task_type": dict(sorted(by_task.items())),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_modality": dict(sorted(by_modality.items())),
        "pathvqa_cases": sum(1 for c in cases if c.get("dataset") == "pathvqa"),
        "multi_hop_cases": sum(1 for c in cases if str(c.get("task_type", "")).startswith("multi_hop")),
        "fine_grained_adversarial_cases": sum(1 for c in cases if "adversarial" in str(c.get("task_type", ""))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full M4 eval cases v2")
    parser.add_argument("--multi-hop-n", type=int, default=20)
    parser.add_argument("--adversarial-n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config.ensure_dirs()
    base_path = config.EVAL_DATA_DIR / "eval_cases_with_pathvqa.json"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing {base_path}; run scripts/build_pathvqa_eval_cases.py first")

    base_cases = load_json(base_path)
    mimic = load_jsonl(config.DATASET_PROCESSED["mimic_cxr"])
    roco = load_jsonl(config.DATASET_PROCESSED["roco"])

    multi_hop = build_multihop_cases(mimic, roco, args.multi_hop_n, args.seed)
    adversarial = build_adversarial_cases(mimic, args.adversarial_n, args.seed)

    if len(multi_hop) < args.multi_hop_n:
        raise RuntimeError(f"Only built {len(multi_hop)} multi-hop cases")
    if len(adversarial) < args.adversarial_n:
        raise RuntimeError(f"Only built {len(adversarial)} adversarial cases")

    full = dedupe_cases(base_cases + multi_hop + adversarial)
    summary = summarize(full)
    summary.update({
        "source_base": str(base_path),
        "output": str(OUT_PATH),
        "added_multi_hop": len(multi_hop),
        "added_adversarial": len(adversarial),
        "project_guide_minima": {
            "pathvqa_cases_min": 30,
            "multi_hop_cases_min": 20,
            "fine_grained_adversarial_cases_min": 15,
        },
        "passes_minima": {
            "pathvqa": summary["pathvqa_cases"] >= 30,
            "multi_hop": summary["multi_hop_cases"] >= 20,
            "fine_grained_adversarial": summary["fine_grained_adversarial_cases"] >= 15,
        },
    })

    OUT_PATH.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
