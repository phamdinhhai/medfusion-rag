"""
notebooks/kaggle_image_embedding.py — Kaggle T4 GPU image embedding with BiomedCLIP.

Upload this script (or paste into a Kaggle notebook) together with:
  - image_manifest.jsonl (upload as Kaggle Dataset)
  - All image folders (vqa_rad/images, pathvqa/images, roco/.../images, mimic_cxr/images)
    OR mount them from existing Kaggle Datasets if already uploaded

Output: image_vectors.npy + image_meta_indexed.jsonl

Estimated time on T4: ~30-45 minutes for 48,892 images (batch_size=32, 224x224).
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# === Configuration ===
MANIFEST_PATH = os.environ.get(
    "KAGGLE_IMAGE_MANIFEST_PATH",
    "/kaggle/input/ks-project-2-corpus/image_manifest.jsonl",
)
OUTPUT_DIR = os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working")
VECTORS_OUTPUT = os.path.join(OUTPUT_DIR, "image_vectors.npy")
META_OUTPUT = os.path.join(OUTPUT_DIR, "image_meta_indexed.jsonl")
ERROR_OUTPUT = os.path.join(OUTPUT_DIR, "image_embedding_errors.jsonl")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "img_checkpoints")

# Root folder on Kaggle that contains dataset image folders.
# Expected examples under this root:
#   vqa_rad/images/train/train_0.jpg
#   pathvqa/images/train/pathvqa-train-0.jpg
#   roco/hf_subset_2_5gb/images/ROCOv2_2023_train_000001.png
#   mimic_cxr/images/main/main-0.jpg
KAGGLE_IMAGE_ROOT = os.environ.get("KAGGLE_IMAGE_ROOT", "/kaggle/input/ks-project-2-data/data")

MODEL_NAME = os.environ.get(
    "KAGGLE_IMAGE_MODEL",
    "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
)
BATCH_SIZE = int(os.environ.get("KAGGLE_IMAGE_BATCH_SIZE", "32"))
CHECKPOINT_EVERY = int(os.environ.get("KAGGLE_IMAGE_CHECKPOINT_EVERY", "1000"))

# === Setup ===
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Install open_clip if needed
try:
    import open_clip
except ImportError:
    os.system("pip install -q open-clip-torch")
    import open_clip

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
print(f"Manifest path: {MANIFEST_PATH}")
print(f"Image root: {KAGGLE_IMAGE_ROOT}")
print(f"Output dir: {OUTPUT_DIR}")
print(f"Batch size: {BATCH_SIZE}")

# === Load model ===
print(f"Loading BiomedCLIP: {MODEL_NAME}")
model, _, preprocess = open_clip.create_model_and_transforms(
    "hf-hub:" + MODEL_NAME,
    device=device,
)
model.eval()
print("Model loaded")

# === Path remapping ===
def resolve_image_path(raw_path: str) -> str:
    """Map local Windows manifest path to Kaggle input path."""
    if not raw_path:
        return raw_path

    p = raw_path.replace("\\", "/")
    if os.path.exists(p):
        return p

    # Manifest was built on Windows, e.g.:
    # D:/Documents/Project/KS_Project_2/data/vqa_rad/images/train/train_0.jpg
    marker = "/data/"
    if marker in p:
        rel = p.split(marker, 1)[1]
        candidate = os.path.join(KAGGLE_IMAGE_ROOT, rel)
        if os.path.exists(candidate):
            return candidate
        return candidate

    # If path is already relative to data root.
    if p.startswith("data/"):
        rel = p[len("data/"):]
        return os.path.join(KAGGLE_IMAGE_ROOT, rel)

    return p


# === Load manifest ===
print("Loading image manifest ...")
records = []
with open(MANIFEST_PATH, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        records.append(r)
print(f"Total images: {len(records)}")

# === Check for resume checkpoint ===
start_idx = 0
existing_vecs = []
existing_meta = []

ckpt_files = sorted(
    [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("img_vecs_") and f.endswith(".npy")]
)
if ckpt_files:
    last_ckpt = os.path.join(CHECKPOINT_DIR, ckpt_files[-1])
    last_vecs = np.load(last_ckpt)
    start_idx = last_vecs.shape[0]
    existing_vecs.append(last_vecs)
    # Load corresponding meta
    meta_ckpt = last_ckpt.replace(".npy", "_meta.jsonl")
    if os.path.exists(meta_ckpt):
        with open(meta_ckpt) as f:
            for line in f:
                existing_meta.append(json.loads(line))
    print(f"Resuming from checkpoint at index {start_idx}")

# === Encode images ===
print(f"Encoding {len(records) - start_idx} remaining images ...")
start_time = time.time()
new_vecs = []
new_meta = []
error_records = []
errors = 0

remaining = records[start_idx:]
for batch_start in tqdm(range(0, len(remaining), BATCH_SIZE), desc="Image batches"):
    batch_records = remaining[batch_start:batch_start + BATCH_SIZE]
    images_tensors = []
    valid_records = []

    for r in batch_records:
        raw_img_path = r.get("image_path", "")
        img_path = resolve_image_path(raw_img_path)
        try:
            img = Image.open(img_path).convert("RGB")
            images_tensors.append(preprocess(img))
            valid_records.append(r)
        except Exception as e:
            errors += 1
            error_record = {
                "global_id": r.get("global_id"),
                "dataset": r.get("dataset"),
                "raw_image_path": raw_img_path,
                "resolved_image_path": img_path,
                "error": str(e),
            }
            error_records.append(error_record)
            if errors <= 10:
                print(f"  Error loading raw={raw_img_path} resolved={img_path}: {e}")

    if not images_tensors:
        continue

    batch_tensor = torch.stack(images_tensors).to(device)
    with torch.no_grad():
        feats = model.encode_image(batch_tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        vecs = feats.cpu().numpy()

    new_vecs.append(vecs)
    new_meta.extend(valid_records)

    # Checkpoint
    total_done = start_idx + len(new_meta)
    if total_done > 0 and total_done % CHECKPOINT_EVERY == 0:
        combined = np.vstack([*existing_vecs, *new_vecs]) if existing_vecs else np.vstack(new_vecs)
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"img_vecs_{total_done}.npy")
        np.save(ckpt_path, combined)
        # Save metadata alongside checkpoint for exact resume.
        meta_ckpt_path = ckpt_path.replace(".npy", "_meta.jsonl")
        combined_meta = existing_meta + new_meta
        with open(meta_ckpt_path, "w", encoding="utf-8") as f:
            for m in combined_meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"  Checkpoint at {total_done}")
        # Free CUDA memory
        torch.cuda.empty_cache()

# === Combine and save ===
all_vecs_parts = [*existing_vecs]
if new_vecs:
    all_vecs_parts.append(np.vstack(new_vecs))

all_vecs = np.vstack(all_vecs_parts) if all_vecs_parts else np.array([])
all_meta = existing_meta + new_meta

print(f"Total encoded: {all_vecs.shape[0]} images, {errors} errors")

np.save(VECTORS_OUTPUT, all_vecs)
with open(META_OUTPUT, "w", encoding="utf-8") as f:
    for m in all_meta:
        f.write(json.dumps(m, ensure_ascii=False) + "\n")

if error_records:
    with open(ERROR_OUTPUT, "w", encoding="utf-8") as f:
        for err in error_records:
            f.write(json.dumps(err, ensure_ascii=False) + "\n")
    print(f"Saved image load errors to {ERROR_OUTPUT}")

elapsed = time.time() - start_time
print(f"Saved vectors to {VECTORS_OUTPUT}")
print(f"Saved metadata to {META_OUTPUT}")
print(f"Encoding time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
print("DONE!")
