"""
scripts/create_qdrant_collections.py — Create Qdrant collections for M2.

Usage:
    docker run -p 6333:6333 qdrant/qdrant
    python scripts/create_qdrant_collections.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing.qdrant_manager import QdrantManager


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    recreate = "--recreate" in sys.argv
    mgr = QdrantManager()
    mgr.create_all(recreate=recreate)
    print("Qdrant collections ready.")
