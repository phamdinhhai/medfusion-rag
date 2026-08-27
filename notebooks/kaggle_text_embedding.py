"""
notebooks/kaggle_text_embedding.py — Kaggle T4 GPU text embedding script.

Upload this script (or paste into a Kaggle notebook) together with:
  - unified_corpus.jsonl (upload as Kaggle Dataset)

Output: text_vectors.npy (download to local machine)

Estimated time on T4: ~15-20 minutes for 114K chunks.

Usage on Kaggle:
  1. Upload unified_corpus.jsonl as a Kaggle Dataset
  2. Create new notebook, enable GPU T4
  3. Paste this script or upload as utility script
  4. Run
  5. Download text_vectors.npy from output
"""

import json
import os
import time

import numpy as np
from tqdm import tqdm

# === Configuration ===
# Adjust these paths based on your Kaggle dataset setup
CORPUS_PATH = "/kaggle/input/ks-project-2-corpus/unified_corpus.jsonl"
OUTPUT_DIR = "/kaggle/working"
VECTORS_OUTPUT = os.path.join(OUTPUT_DIR, "text_vectors.npy")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

MODEL_NAME = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 128   # T4 16GB can handle larger batches
CHECKPOINT_EVERY = 5000  # Save checkpoint every N records

# === Setup ===
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Install sentence-transformers if not present
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    os.system("pip install -q sentence-transformers")
    from sentence_transformers import SentenceTransformer

# === Load corpus ===
print("Loading corpus...")
texts = []
with open(CORPUS_PATH, encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        texts.append(c["text"])

print(f"Loaded {len(texts)} chunks")

# === Check for resume checkpoint ===
start_idx = 0
existing_vecs = []

checkpoint_files = sorted(
    [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("vectors_") and f.endswith(".npy")]
)
if checkpoint_files:
    last_ckpt = checkpoint_files[-1]
    last_vecs = np.load(os.path.join(CHECKPOINT_DIR, last_ckpt))
    start_idx = last_vecs.shape[0]
    existing_vecs.append(last_vecs)
    print(f"Resuming from checkpoint: {last_ckpt} ({start_idx} vectors)")

# === Load model ===
print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME, device="cuda")
print("Model loaded on GPU")

# === Encode ===
print(f"Encoding {len(texts) - start_idx} remaining texts ...")
start_time = time.time()

remaining_texts = texts[start_idx:]
if remaining_texts:
    vectors = model.encode(
        remaining_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    existing_vecs.append(vectors)

# === Combine and save ===
all_vectors = np.vstack(existing_vecs)
print(f"Total vectors: {all_vectors.shape}")

np.save(VECTORS_OUTPUT, all_vectors)
elapsed = time.time() - start_time
print(f"Saved to {VECTORS_OUTPUT}")
print(f"Encoding time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

# Also save final checkpoint
np.save(os.path.join(CHECKPOINT_DIR, f"vectors_final_{all_vectors.shape[0]}.npy"), all_vectors)

print("DONE!")
