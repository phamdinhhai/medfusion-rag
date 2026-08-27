
"""
retrieval/region_proposer.py — Lightweight patch/region proposal for image queries.

This implements the PROJECT_GUIDE region-level stretch in a local-first way:
- no detector training,
- deterministic 3x3 grid + center crop,
- used at query time for uploaded/query images,
- results are aggregated back to source images while preserving region evidence labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


@dataclass(frozen=True)
class RegionPatch:
    region_id: str
    image_path: str
    bbox_xyxy: tuple[int, int, int, int]


class GridRegionProposer:
    """Generate deterministic grid/center patches for region-aware image search."""

    def __init__(self, grid_size: int = 3, include_full: bool = True, include_center: bool = True):
        self.grid_size = grid_size
        self.include_full = include_full
        self.include_center = include_center

    def create_patch_files(self, image_path: str, tmpdir: str | Path) -> list[RegionPatch]:
        src = Path(image_path)
        out_dir = Path(tmpdir)
        image = Image.open(src).convert("RGB")
        w, h = image.size
        patches: list[RegionPatch] = []

        if self.include_full:
            full_path = out_dir / "region_full.jpg"
            image.save(full_path)
            patches.append(RegionPatch("full", str(full_path), (0, 0, w, h)))

        cell_w = max(1, w // self.grid_size)
        cell_h = max(1, h // self.grid_size)
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                x1 = gx * cell_w
                y1 = gy * cell_h
                x2 = w if gx == self.grid_size - 1 else min(w, (gx + 1) * cell_w)
                y2 = h if gy == self.grid_size - 1 else min(h, (gy + 1) * cell_h)
                crop = image.crop((x1, y1, x2, y2))
                region_id = f"grid_{gy}_{gx}"
                patch_path = out_dir / f"region_{region_id}.jpg"
                crop.save(patch_path)
                patches.append(RegionPatch(region_id, str(patch_path), (x1, y1, x2, y2)))

        if self.include_center:
            side_w = int(w * 0.60)
            side_h = int(h * 0.60)
            x1 = max(0, (w - side_w) // 2)
            y1 = max(0, (h - side_h) // 2)
            x2 = min(w, x1 + side_w)
            y2 = min(h, y1 + side_h)
            crop = image.crop((x1, y1, x2, y2))
            patch_path = out_dir / "region_center.jpg"
            crop.save(patch_path)
            patches.append(RegionPatch("center", str(patch_path), (x1, y1, x2, y2)))

        return patches

    @staticmethod
    def anatomical_proxy_label(region_id: str) -> str:
        """Map deterministic grid regions to coarse CXR anatomical proxy labels.

        These labels are heuristic and intended for explainability/reporting only;
        they are not lesion-level localization.
        """
        mapping = {
            "full": "full_image",
            "center": "cardiomediastinal_center",
            "grid_0_0": "right_upper_lung_or_shoulder",
            "grid_0_1": "upper_mediastinum",
            "grid_0_2": "left_upper_lung_or_shoulder",
            "grid_1_0": "right_mid_lung",
            "grid_1_1": "cardiac_silhouette_hilum",
            "grid_1_2": "left_mid_lung",
            "grid_2_0": "right_lower_lung_costophrenic_angle",
            "grid_2_1": "lower_mediastinum_upper_abdomen",
            "grid_2_2": "left_lower_lung_costophrenic_angle",
        }
        return mapping.get(region_id, region_id)

    def temporary_patches(self, image_path: str):
        """Context manager returning temporary patch files."""
        return TemporaryDirectory(prefix="rag_regions_")
