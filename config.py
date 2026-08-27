"""
config.py — Central configuration for Medical Multimodal Fine-grained RAG Agent
All paths use pathlib.Path (cross-platform, no hardcoded backslash)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

# ─────────────────────────────────────────────────────────────────
# Environment flag — switch between local dev and Kaggle
# ─────────────────────────────────────────────────────────────────
ENV: Literal["local", "kaggle"] = os.environ.get("RAG_ENV", "local")  # type: ignore[assignment]

# ─────────────────────────────────────────────────────────────────
# Root paths
# ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

if ENV == "local":
    DATA_ROOT = PROJECT_ROOT / "data"
    OUTPUT_ROOT = PROJECT_ROOT
else:  # kaggle
    DATA_ROOT = Path("/kaggle/input/ks-project-2-data")
    OUTPUT_ROOT = Path("/kaggle/working")

# ─────────────────────────────────────────────────────────────────
# Dataset paths
# ─────────────────────────────────────────────────────────────────
PROCESSED_DIR = DATA_ROOT / "processed"

DATASET_PROCESSED = {
    "medqa":     PROCESSED_DIR / "medqa_processed.jsonl",
    "bioasq":    PROCESSED_DIR / "bioasq_processed.jsonl",
    "vqa_rad":   PROCESSED_DIR / "vqa_rad_processed.jsonl",
    "pathvqa":   PROCESSED_DIR / "pathvqa_processed.jsonl",
    "roco":      PROCESSED_DIR / "roco_processed.jsonl",
    "mimic_cxr": PROCESSED_DIR / "mimic_cxr_processed.jsonl",
}

# Eval data
EVAL_DIR = DATA_ROOT  # eval JSONs live alongside data
EVAL_CASES_FINAL = DATA_ROOT / "eval_cases_final.json"
EVAL_DATA_DIR = PROJECT_ROOT / "eval_data"

# ─────────────────────────────────────────────────────────────────
# Output artifacts (M1)
# ─────────────────────────────────────────────────────────────────
PIPELINE_OUTPUT_DIR = OUTPUT_ROOT / "pipeline_output"
UNIFIED_CORPUS_PATH = PIPELINE_OUTPUT_DIR / "unified_corpus.jsonl"
IMAGE_MANIFEST_PATH = PIPELINE_OUTPUT_DIR / "image_manifest.jsonl"

REPORTS_DIR = OUTPUT_ROOT / "reports"
LOGS_DIR = OUTPUT_ROOT / "logs"

# ─────────────────────────────────────────────────────────────────
# Model configuration
# ─────────────────────────────────────────────────────────────────
# Text embedding — BAAI/bge-base-en-v1.5 as baseline
TEXT_EMBEDDING_MODEL = os.environ.get(
    "TEXT_EMBEDDING_MODEL",
    "BAAI/bge-base-en-v1.5"
)
TEXT_EMBEDDING_DIM = 768

# Image embedding — BiomedCLIP as primary
IMAGE_EMBEDDING_MODEL = os.environ.get(
    "IMAGE_EMBEDDING_MODEL",
    "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)
IMAGE_EMBEDDING_DIM = 512

# Re-ranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# LLM for answer synthesis (API-based, no local VRAM)
# Security: API keys must stay in environment variables, never in source files.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openrouter")  # "openrouter" | "openai"
USE_LLM_SYNTHESIS = os.environ.get("USE_LLM_SYNTHESIS", "1").lower() in {"1", "true", "yes", "on"}
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/owl-alpha")
ANTHROPIC_MODEL = "claude-3-haiku-20240307"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "700"))

# ─────────────────────────────────────────────────────────────────
# Compute configuration
# ─────────────────────────────────────────────────────────────────
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Batch sizes — conservative for RTX 2050 4GB VRAM
TEXT_BATCH_SIZE = 64 if ENV == "kaggle" else 32
IMAGE_BATCH_SIZE = 16 if ENV == "kaggle" else 8  # Very conservative for 4GB VRAM
RERANK_BATCH_SIZE = 32

# Embedding checkpoint — save every N records (Kaggle session safety)
EMBED_CHECKPOINT_EVERY = 500 if ENV == "kaggle" else 200

# ─────────────────────────────────────────────────────────────────
# Qdrant configuration
# ─────────────────────────────────────────────────────────────────
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
QDRANT_COLLECTION_TEXT = "text_chunks"
QDRANT_COLLECTION_IMAGES = "images"
QDRANT_DISTANCE = "Cosine"

# ─────────────────────────────────────────────────────────────────
# Chunking configuration
# ─────────────────────────────────────────────────────────────────
CHUNK_MAX_TOKENS = 300      # target max tokens per chunk
CHUNK_OVERLAP_TOKENS = 50   # overlap between consecutive chunks
CHUNK_MIN_CHARS = 50        # discard chunks shorter than this

# ─────────────────────────────────────────────────────────────────
# Retrieval configuration
# ─────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K_DENSE = 20   # before rerank
RETRIEVAL_TOP_K_SPARSE = 20
RETRIEVAL_TOP_K_FINAL = 5    # after rerank, fed to LLM
RRF_K = 60                   # RRF constant (standard)
SCORE_THRESHOLD = 0.4        # below this: low confidence

# ─────────────────────────────────────────────────────────────────
# Agent configuration
# ─────────────────────────────────────────────────────────────────
AGENT_MAX_TOOL_CALLS = 4    # bounded budget per query
AGENT_MAX_RETRIES = 1       # max retry per route

# ─────────────────────────────────────────────────────────────────
# Helper — ensure output directories exist
# ─────────────────────────────────────────────────────────────────
def ensure_dirs() -> None:
    """Create all output directories if they don't exist."""
    for d in [PIPELINE_OUTPUT_DIR, REPORTS_DIR, LOGS_DIR, EVAL_DATA_DIR]:
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print(f"ENV         : {ENV}")
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"DATA_ROOT   : {DATA_ROOT}")
    print(f"DEVICE      : {DEVICE}")
    print(f"PROCESSED   : {PROCESSED_DIR}")
    for ds, p in DATASET_PROCESSED.items():
        exists = "✓" if p.exists() else "✗"
        print(f"  [{exists}] {ds:12s}: {p}")
