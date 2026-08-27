"""
src/adapters/__init__.py — Dataset adapter package.

Each module provides a `load(processed_path: Path) -> Generator[CanonicalRecord]` function.
"""
from src.adapters import (
    medqa_adapter,
    bioasq_adapter,
    vqa_rad_adapter,
    pathvqa_adapter,
    roco_adapter,
    mimic_cxr_adapter,
)

__all__ = [
    "medqa_adapter",
    "bioasq_adapter",
    "vqa_rad_adapter",
    "pathvqa_adapter",
    "roco_adapter",
    "mimic_cxr_adapter",
]
