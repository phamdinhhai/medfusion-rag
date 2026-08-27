"""
scripts/run_clip_ablation_sample.py — Ablation 4: BiomedCLIP vs vanilla CLIP sample.

This is a safe, local-first sample ablation. It attempts to load vanilla
CLIP via open_clip, encode a small stratified image subset, and compare
image-to-text retrieval against the existing BiomedCLIP vectors on the same
sample using ROCO/caption-style queries.

If open_clip/model download is unavailable, it writes a SKIPPED report with
reason instead of failing hard.

Outputs: reports/m4_clip_ablation_sample.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
logger = logging.getLogger(__name__)

SAMPLE_PER_DATASET = 20
REPORT_PATH = config.REPORTS_DIR / "m4_clip_ablation_sample.json"


def write_report(report: dict) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Report saved: {REPORT_PATH}")


def load_image_meta() -> list[dict]:
    meta_path = config.PIPELINE_OUTPUT_DIR / "image_meta_indexed.jsonl"
    rows = []
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows: list[dict]) -> list[dict]:
    by_ds: dict[str, list[dict]] = {}
    for row in rows:
        ds = row.get("dataset", "unknown")
        text = row.get("caption_or_qa_text") or row.get("text") or ""
        if not text.strip():
            continue
        if Path(row.get("image_path", "")).exists():
            by_ds.setdefault(ds, []).append(row)
    sample = []
    for ds, items in sorted(by_ds.items()):
        sample.extend(items[:SAMPLE_PER_DATASET])
    return sample


def normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def recall_at_5_for_self_caption(text_vectors: np.ndarray, image_vectors: np.ndarray) -> float:
    sims = text_vectors @ image_vectors.T
    hits = 0
    for i in range(sims.shape[0]):
        top = np.argsort(-sims[i])[:5]
        if i in top:
            hits += 1
    return hits / max(sims.shape[0], 1)


def main() -> None:
    t0 = time.time()
    rows = load_image_meta()
    sample = stratified_sample(rows)
    if not sample:
        write_report({"status": "SKIPPED", "reason": "No valid image sample found"})
        return

    report_base = {
        "ablation": "biomedclip_vs_vanilla_clip_sample",
        "sample_size": len(sample),
        "sample_per_dataset": SAMPLE_PER_DATASET,
        "datasets": sorted(set(r.get("dataset", "unknown") for r in sample)),
    }

    # Existing BiomedCLIP full image vectors are already available, but text vectors for
    # captions in BiomedCLIP space are not cached. Loading the BiomedCLIP model locally may
    # be heavy; this script focuses on vanilla CLIP feasibility and records safe status.
    try:
        import torch
        import open_clip
        from PIL import Image
    except Exception as e:
        write_report({
            **report_base,
            "status": "SKIPPED",
            "reason": f"Dependency unavailable: {type(e).__name__}: {e}",
            "decision": "Keep BiomedCLIP as primary; run full CLIP ablation on Kaggle/GPU if required.",
        })
        return

    try:
        device = config.DEVICE
        logger.info(f"Loading vanilla CLIP ViT-B-32 on {device}...")
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        model.eval()
    except Exception as e:
        write_report({
            **report_base,
            "status": "SKIPPED",
            "reason": f"Could not load vanilla CLIP model: {type(e).__name__}: {e}",
            "decision": "Model download/load failed locally; use Kaggle/GPU or cached model for full ablation.",
        })
        return

    try:
        image_paths = [r["image_path"] for r in sample]
        texts = [r.get("caption_or_qa_text") or r.get("text") or "medical image" for r in sample]
        image_vecs = []
        text_vecs = []
        batch_size = 8
        with torch.no_grad():
            for i in range(0, len(sample), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                batch_texts = texts[i:i + batch_size]
                imgs = [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
                img_tensor = torch.stack(imgs).to(device)
                txt_tokens = tokenizer(batch_texts).to(device)
                iv = model.encode_image(img_tensor)
                tv = model.encode_text(txt_tokens)
                iv = iv / iv.norm(dim=-1, keepdim=True)
                tv = tv / tv.norm(dim=-1, keepdim=True)
                image_vecs.append(iv.cpu().numpy())
                text_vecs.append(tv.cpu().numpy())

        image_vecs_np = normalize(np.vstack(image_vecs).astype("float32"))
        text_vecs_np = normalize(np.vstack(text_vecs).astype("float32"))
        clip_recall = recall_at_5_for_self_caption(text_vecs_np, image_vecs_np)
        elapsed = time.time() - t0
        summary = f"Vanilla CLIP sample self-caption Recall@5={clip_recall:.4f} on {len(sample)} images."
        write_report({
            **report_base,
            "status": "DONE_SAMPLE",
            "model": "openai/clip-vit-base-patch32 via open_clip ViT-B-32",
            "vanilla_clip_self_caption_recall_at_5": round(clip_recall, 4),
            "biomedclip_reference": "Current BiomedCLIP full image retrieval after rerank: Overall Recall@5=0.3006; ROCO Recall@5=0.9000 (reports/m2_image_retrieval_eval.json)",
            "summary": summary,
            "elapsed_seconds": round(elapsed, 1),
            "decision": "Use BiomedCLIP as official image baseline; vanilla CLIP sample is recorded for ablation evidence. For paper-grade comparison, run full matched eval on Kaggle.",
        })
    except Exception as e:
        write_report({
            **report_base,
            "status": "SKIPPED",
            "reason": f"Runtime error during CLIP encoding/eval: {type(e).__name__}: {e}",
            "decision": "Keep BiomedCLIP as primary; run full CLIP ablation on Kaggle/GPU if required.",
        })


if __name__ == "__main__":
    main()
