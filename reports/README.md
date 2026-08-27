# Evaluation Reports

This directory contains versioned evidence from MedFusion RAG experiments. Most JSON and stdout files are **generated artifacts**, not application source code.

## Curated entry points

- [`bao_cao_do_an_hoan_chinh.md`](bao_cao_do_an_hoan_chinh.md) — complete Vietnamese project report.
- [`final_report_draft.md`](final_report_draft.md) — technical final-report draft.
- [`project_completion_checklist.md`](project_completion_checklist.md) — milestone and readiness checklist.
- [`product_readiness_report.md`](product_readiness_report.md) — prototype-readiness gates.
- [`m4_ablation_summary.md`](m4_ablation_summary.md) — ablation overview.
- [`final_validation_summary.json`](final_validation_summary.json) — machine-readable final validation.

## Reproducibility

Runner and analysis scripts live under [`scripts/`](../scripts/). Their module docstrings identify the report files they generate. Typical commands include:

```powershell
python scripts/run_m2_baseline_eval.py
python scripts/run_m3_agent_tests.py
python scripts/run_final_validation.py
python scripts/run_product_readiness_check.py
```

Some evaluations require local datasets and prebuilt indexes under `data/` and `pipeline_output/`; these large artifacts are intentionally excluded from Git.

## Retention policy

Committed reports provide benchmark provenance for the current project milestone. Future transient runs, debug stdout, and large failure-analysis dumps should remain local unless they support a documented result. Never commit patient data, credentials, model weights, vectors, or raw gated datasets.
