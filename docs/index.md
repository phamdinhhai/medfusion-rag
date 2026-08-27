# MedFusion RAG Documentation

This directory contains maintained design and operational documentation. Start with the repository [README](../README.md) for installation and common commands.

## Core documentation

| Document | Purpose |
|---|---|
| [Project guide](project-guide.md) | Architecture, milestones, dataset assumptions, evaluation design, and acceptance criteria |
| [M2 workflow](m2_workflow.md) | Text indexing and retrieval evaluation workflow |
| [Kaggle image embedding runbook](kaggle_image_embedding_runbook.md) | GPU workflow for image vectors and local import |
| [Report template](report-template.md) | Final report structure |
| [Slide deck](presentation/slide-deck.md) | Defense/demo presentation content |

## Evaluation evidence

- [`eval_data/`](../eval_data/) contains versioned evaluation cases.
- [`reports/`](../reports/) contains benchmark outputs and curated summaries.
- [`reports/README.md`](../reports/README.md) explains which files are generated and how to reproduce them.

## Data policy

Raw datasets, model vectors, FAISS indexes, Qdrant state, logs, caches, and secrets are local-only. They are intentionally excluded from Git; see [`.gitignore`](../.gitignore).
