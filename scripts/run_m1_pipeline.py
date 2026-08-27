"""
scripts/run_m1_pipeline.py — M1 Data Pipeline Orchestration

Full M1 execution pipeline:
1. Validate raw processed data (pre-check)
2. Load all 6 datasets through adapters → CanonicalRecords
3. Chunk records → ChunkRecords (fine-grained)
4. Deduplicate by chunk_id
5. Write unified_corpus.jsonl
6. Build image_manifest.jsonl
7. Validate output (post-check)

Usage:
    python scripts/run_m1_pipeline.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from config import DATASET_PROCESSED, ensure_dirs

from src.schema import CanonicalRecord, ChunkRecord
from src.pipeline.chunk import Chunker
from src.pipeline.dedupe import Deduper
from src.pipeline.build_image_manifest import build_manifest, save_manifest

# Import adapters
from src.adapters import (
    medqa_adapter,
    bioasq_adapter,
    vqa_rad_adapter,
    pathvqa_adapter,
    roco_adapter,
    mimic_cxr_adapter,
)

# Adapter registry — maps dataset name to loader module
ADAPTER_MAP = {
    "medqa":     medqa_adapter,
    "bioasq":    bioasq_adapter,
    "vqa_rad":   vqa_rad_adapter,
    "pathvqa":   pathvqa_adapter,
    "roco":      roco_adapter,
    "mimic_cxr": mimic_cxr_adapter,
}


def setup_logging():
    """Configure logging to both console and file."""
    log_dir = config.LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                log_dir / "m1_pipeline.log",
                mode="w",
                encoding="utf-8",
            ),
        ],
    )


def main():
    """Run the complete M1 data pipeline."""
    setup_logging()
    logger = logging.getLogger("m1_pipeline")
    ensure_dirs()

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("Starting M1 Data Pipeline")
    logger.info("=" * 60)

    # ─────────────────────────────────────────
    # Step 1: Load all datasets via adapters
    # ─────────────────────────────────────────
    logger.info("\n--- Step 1: Loading datasets through adapters ---")
    all_records: list[CanonicalRecord] = []
    load_stats: dict[str, int] = {}

    for ds_name, adapter_module in ADAPTER_MAP.items():
        ds_path = DATASET_PROCESSED.get(ds_name)
        if ds_path is None or not ds_path.exists():
            logger.warning(f"Skipping {ds_name}: file not found at {ds_path}")
            continue

        logger.info(f"Loading {ds_name} from {ds_path}...")
        records = list(adapter_module.load(ds_path))
        all_records.extend(records)
        load_stats[ds_name] = len(records)
        logger.info(f"  -> {len(records)} records loaded")

    total_records = len(all_records)
    logger.info(f"\nTotal records loaded: {total_records}")
    for ds, cnt in load_stats.items():
        logger.info(f"  {ds:15s}: {cnt}")

    # ─────────────────────────────────────────
    # Step 2: Chunk records (fine-grained)
    # ─────────────────────────────────────────
    logger.info("\n--- Step 2: Chunking records ---")
    chunker = Chunker(max_chars=600)
    all_chunks: list[ChunkRecord] = []
    chunk_stats: dict[str, int] = {}

    for record in all_records:
        chunks = chunker.chunk(record)
        all_chunks.extend(chunks)
        ds = record.dataset
        chunk_stats[ds] = chunk_stats.get(ds, 0) + len(chunks)

    logger.info(f"Total chunks before dedup: {len(all_chunks)}")
    for ds, cnt in chunk_stats.items():
        source_cnt = load_stats.get(ds, 0)
        ratio = cnt / source_cnt if source_cnt > 0 else 0
        logger.info(f"  {ds:15s}: {cnt} chunks (from {source_cnt} records, {ratio:.2f}x)")

    # ─────────────────────────────────────────
    # Step 3: Deduplicate
    # ─────────────────────────────────────────
    logger.info("\n--- Step 3: Deduplicating ---")
    deduper = Deduper()
    unique_chunks = deduper.dedupe(all_chunks)
    logger.info(deduper.report())

    # ─────────────────────────────────────────
    # Step 4: Write unified_corpus.jsonl
    # ─────────────────────────────────────────
    logger.info("\n--- Step 4: Writing unified_corpus.jsonl ---")
    output_path = config.UNIFIED_CORPUS_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in unique_chunks:
            f.write(chunk.model_dump_json() + "\n")

    logger.info(f"Written {len(unique_chunks)} chunks to {output_path}")

    # ─────────────────────────────────────────
    # Step 5: Build image manifest
    # ─────────────────────────────────────────
    logger.info("\n--- Step 5: Building image manifest ---")
    image_manifest = build_manifest(all_records)
    save_manifest(image_manifest, config.IMAGE_MANIFEST_PATH)

    # ─────────────────────────────────────────
    # Step 6: Write summary report
    # ─────────────────────────────────────────
    elapsed = time.time() - start_time
    
    summary = {
        "pipeline": "M1_data_pipeline",
        "elapsed_seconds": round(elapsed, 2),
        "source_records": load_stats,
        "total_source_records": total_records,
        "chunk_stats": chunk_stats,
        "dedup_stats": deduper.stats(),
        "total_unique_chunks": len(unique_chunks),
        "image_manifest_count": len(image_manifest),
        "output_files": {
            "unified_corpus": str(output_path),
            "image_manifest": str(config.IMAGE_MANIFEST_PATH),
        },
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = config.REPORTS_DIR / "m1_pipeline_run.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"M1 Pipeline Complete in {elapsed:.1f}s")
    logger.info(f"  Unified corpus : {len(unique_chunks)} chunks")
    logger.info(f"  Image manifest : {len(image_manifest)} images")
    logger.info(f"  Report saved   : {summary_path}")
    logger.info("=" * 60)

    return summary


if __name__ == "__main__":
    main()
