# MedFusion RAG

> A fine-grained multimodal Retrieval-Augmented Generation system for medical text and images.

MedFusion RAG combines canonical medical datasets, hybrid text retrieval, medical image retrieval, bounded agentic reasoning, and traceable citations in one reproducible research pipeline. It accepts text or text-plus-image queries and returns evidence-grounded answers linked back to dataset records and source images.

> **Project context:** Đồ án 2 — Chương trình Kỹ sư Generative AI, Đại học Bách khoa Hà Nội.

## Highlights

- **Multimodal retrieval:** retrieves medical passages, reports, captions, and images.
- **Fine-grained evidence:** chunks text at approximately 150–400 tokens instead of retrieving entire documents.
- **Hybrid search:** combines dense embeddings, BM25, FAISS/Qdrant, and reranking.
- **Medical vision:** supports BiomedCLIP-based image embeddings and image-aware retrieval.
- **Bounded agent:** routes queries through a controlled ReAct-style loop with a fixed tool budget.
- **Traceable citations:** binds answers to `dataset`, `record_id`, `image_path`, and text spans where available.
- **Reproducible evaluation:** includes retrieval, answer, citation, fine-grained, safety, and ablation workflows.

## Supported datasets

| Dataset | Local records | Modality | Primary role |
|---|---:|---|---|
| MedQA | 12,723 | Text QA | Medical knowledge retrieval and QA |
| BioASQ | 8,216 | Biomedical text QA | Biomedical evidence retrieval |
| VQA-RAD | 2,244 | Image + QA | Radiology visual question answering |
| PathVQA | 3,600 | Image + QA | Pathology VQA; local subset capped below 1 GB |
| ROCO | 12,415 | Image + caption | Medical image-caption retrieval; local 2.5 GB subset |
| MIMIC-CXR | 30,633 | Report + image | Chest radiograph report/image retrieval |

Datasets are not committed to Git. Access and usage remain subject to each dataset's license and, for gated datasets such as MIMIC-CXR, its credentialing requirements.

## Architecture

```text
User query (text or text + image)
        |
        v
Query classifier / translator
        |
        v
Bounded agent loop (max 4 tool calls)
        |
        +--> hybrid text search
        +--> image search
        +--> concept filtering
        +--> reranking
        |
        v
Evidence quality and clinical consistency checks
        |
        v
Answer synthesis -> citation binding -> grounded response
```

### Retrieval stack

| Layer | Default implementation |
|---|---|
| Text embeddings | `BAAI/bge-base-en-v1.5` |
| Image embeddings | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |
| Sparse retrieval | BM25 (`rank-bm25`) |
| Vector search | FAISS and/or Qdrant |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer synthesis | OpenRouter/OpenAI-compatible API |
| Demo | Streamlit |

## Repository layout

```text
medfusion-rag/
├── .github/workflows/ci.yml  # Lightweight offline CI
├── config.py                 # Central paths, models, and runtime configuration
├── pyproject.toml            # Package and test/tool configuration
├── src/
│   ├── adapters/             # Dataset-specific normalization adapters
│   ├── pipeline/             # Validation, chunking, deduplication, corpus building
│   ├── indexing/             # Text/image embeddings, FAISS, and Qdrant
│   ├── retrieval/            # Hybrid text, image, concept, region, and reranking
│   ├── agent/                # Routing, bounded agent loop, synthesis, safety checks
│   ├── eval/                 # Retrieval, answer, citation, product, and ablation metrics
│   ├── app/                  # Streamlit application
│   └── schema.py             # Shared data contracts
├── scripts/                  # Reproducible pipeline and evaluation entry points
├── tests/                    # Fast offline smoke/regression tests
├── eval_data/                # Versioned evaluation cases (no raw datasets)
├── notebooks/                # Kaggle GPU embedding workflows
├── docs/                     # Maintained guides, workflows, and presentation material
├── reports/                  # Versioned benchmark evidence and curated summaries
└── requirements.txt          # Full runtime dependency set
```

Raw datasets, generated corpus files, vectors, indexes, logs, model weights, and credentials are intentionally excluded through `.gitignore`.

## Installation

### Requirements

- Python 3.10 or newer
- Git
- Optional: CUDA-capable GPU for embedding generation
- Optional: Docker for local Qdrant

### Windows quick setup

```powershell
git clone https://github.com/phamdinhhai/medfusion-rag.git
Set-Location medfusion-rag
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install -e ".[test]"
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

For a minimal offline development environment, install only the package and test extras:

```powershell
python -m pip install -e ".[test]"
```

Alternatively, run the full Windows setup:

```powershell
.\setup.bat
```

## Configuration

Keep API keys outside source control. Copy [`.env.example`](.env.example) to `.env` and replace only the values you need:

```powershell
Copy-Item .env.example .env
```

Common variables include:

```dotenv
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=google/gemini-2.5-flash

# Optional Qdrant Cloud configuration
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_key_here
```

The main defaults are defined in [`config.py`](config.py). Set `RAG_ENV=kaggle` when using the Kaggle data/output layout.

## Data preparation

Place authorized datasets under `data/processed/` using the canonical processed filenames defined in `config.py`:

```text
data/processed/
├── medqa_processed.jsonl
├── bioasq_processed.jsonl
├── vqa_rad_processed.jsonl
├── pathvqa_processed.jsonl
├── roco_processed.jsonl
└── mimic_cxr_processed.jsonl
```

Run validation and build the unified corpus:

```powershell
python src/pipeline/validate_raw.py
python scripts/run_m1_pipeline.py
```

Generated artifacts are written to `pipeline_output/` and remain untracked.

## Indexing

Build the fast BM25 baseline:

```powershell
python scripts/run_m2_bm25_quick.py
```

Build text embeddings/indexes locally:

```powershell
python scripts/run_m2_text_index.py
```

GPU-oriented text and image embedding workflows are available in:

- `notebooks/kaggle_text_embedding.py`
- `notebooks/kaggle_image_embedding.py`

Qdrant can be started locally with:

```powershell
docker run -d --name medfusion-qdrant -p 6333:6333 qdrant/qdrant
```

## Query and agent workflows

Useful smoke/demo entry points include:

```powershell
python scripts/search_text_cli.py
python scripts/search_image_cli.py
python scripts/run_agent_smoke.py
python scripts/run_agent_text_demo.py
python scripts/run_agent_multimodal_demo.py
```

Run the Streamlit interface:

```powershell
streamlit run src/app/streamlit_app.py
```

## Evaluation and tests

Run the fast offline checks before submitting changes:

```powershell
python -m compileall -q src scripts config.py
python -m pytest
```

The repository also includes full workflows for retrieval, answer quality, citation quality, multimodal robustness, safety, confidence calibration, and ablation studies:

```powershell
python scripts/run_m2_baseline_eval.py
python scripts/run_answer_accuracy_eval.py
python scripts/run_finegrained_ablation.py
python scripts/run_e2e_medical_safety_tests.py
python scripts/run_final_validation.py
```

Full evaluations can require local datasets, generated vectors/indexes, model downloads, or API access. See the [documentation index](docs/index.md) and [reports policy](reports/README.md).

## Project status

The project currently contains an end-to-end research implementation for:

- canonical six-dataset ingestion,
- unified text/image corpus construction,
- BM25 and neural indexing workflows,
- hybrid multimodal retrieval,
- bounded medical RAG agent orchestration,
- citation and evidence-quality checks,
- evaluation and ablation tooling,
- Streamlit demonstration UI.

Large-scale embedding generation and full benchmark reproduction depend on local/Kaggle compute, authorized datasets, and optional external model/API access.

## Reproducibility and data policy

- Dataset binaries and protected medical data are never committed to this repository.
- Generated embeddings and vector indexes are reproducible artifacts, not source files.
- PathVQA is locally constrained below 1 GB; ROCO uses a 2.5 GB subset.
- Randomized evaluation workflows should record seeds and configuration in reports.
- Do not commit `.env`, API keys, Kaggle credentials, or Qdrant snapshots.

## Medical-use disclaimer

> [!WARNING]
> MedFusion RAG is a research and educational project. It is not a medical device and must not be used for diagnosis, treatment decisions, or emergency guidance. Model outputs can be incomplete or incorrect and require review by qualified healthcare professionals.

## License

Source code licensing is provided in `LICENSE`. Dataset and pretrained-model licenses are governed by their respective owners and may impose additional restrictions.

## Citation

If this repository supports your work, cite the repository URL and the exact commit used to reproduce your experiments:

```text
https://github.com/phamdinhhai/medfusion-rag
```
