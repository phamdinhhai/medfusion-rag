"""
indexing/image_embedder.py — Image embedding wrapper.

Primary model: BiomedCLIP. The implementation is intentionally defensive:
- lazy-load model only when needed
- always supports CPU fallback
- conservative batch sizes for RTX 2050 4GB VRAM
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)


class ImageEmbedder:
    """BiomedCLIP/OpenCLIP image+text embedding wrapper."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or config.IMAGE_EMBEDDING_MODEL
        self.device = device or config.DEVICE
        self.model = None
        self.preprocess = None
        self.tokenizer = None

    def load(self):
        """Lazy-load OpenCLIP model and preprocessors."""
        if self.model is None:
            import open_clip
            logger.info(f"Loading image embedding model: {self.model_name} on {self.device}")
            # BiomedCLIP is available via HF hub through open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                "hf-hub:" + self.model_name,
                device=self.device,
            )
            self.tokenizer = open_clip.get_tokenizer("hf-hub:" + self.model_name)
            self.model.eval()
        return self.model

    def encode_images(self, image_paths: list[str], batch_size: int | None = None) -> np.ndarray:
        """Encode image files into normalized vectors."""
        import torch
        self.load()
        batch_size = batch_size or config.IMAGE_BATCH_SIZE
        vectors = []

        with torch.no_grad():
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                images = []
                for p in batch_paths:
                    img = Image.open(p).convert("RGB")
                    images.append(self.preprocess(img))
                image_tensor = torch.stack(images).to(self.device)
                feats = self.model.encode_image(image_tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                vectors.append(feats.cpu().numpy())

        return np.vstack(vectors)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode text queries into the same CLIP space for text-to-image search."""
        import torch
        self.load()
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy()
