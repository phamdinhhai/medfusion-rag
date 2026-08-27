"""
scripts/run_m2_text_index.py — M2a: Encode text chunks + build FAISS + BM25 index.

This script:
  1. Reads unified_corpus.jsonl
  2. Encodes all text chunks with TextEmbedder (sentence-transformers)
  3. Saves FAISS index (vectors) + BM25 index (pickle)
  4. Also attempts Qdrant upsert if Qdrant is available

Output:
  pipeline_output/indexes/text_faiss.index
  pipeline_output/indexes/text_meta.jsonl
  pipeline_output/indexes/bm25.pkl
  reports/m2_index_stats.json

Usage:
  python scripts/run_m2_text_index.py [--limit N]    # --limit for smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

import config
from config import ensure_dirs
from src.indexing.text_embedder import TextEmbedder
from src.indexing.faiss_index import FaissTextIndex

logger = logging.getLogger(__name__)


# Output paths
INDEX_DIR = config.PIPELINE_OUTPUT_DIR / "indexes"
FAISS_INDEX_PATH = INDEX_DIR / "text_faiss.index"
FAISS_META_PATH  = INDEX_DIR / "text_meta.jsonl"
BM25_PICKLE_PATH = INDEX_DIR / "bm25.pkl"


def setup_logging():
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "m2_text_index.log", mode="w", encoding="utf-8"),
        ],
    )


def load_corpus(limit: int | None = None) -> list[dict]:
    """Load chunks from unified_corpus.jsonl."""
    chunks = []
    with open(config.UNIFIED_CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
            if limit and len(chunks) >= limit:
                break
    logger.info(f"Loaded {len(chunks)} chunks from corpus")
    return chunks


def encode_texts(chunks: list[dict], embedder: TextEmbedder) -> np.ndarray:
    """Batch encode all chunk texts. Returns float32 ndarray (N, dim)."""
    texts = [c["text"] for c in chunks]
    logger.info(f"Encoding {len(texts)} texts with {embedder.model_name} ...")
    
    all_vecs = []
    batch_size = config.TEXT_BATCH_SIZE

    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding text batches"):
        batch = texts[i : i + batch_size]
        vecs = embedder.encode(batch, batch_size=batch_size)
        all_vecs.append(vecs)

        # Save checkpoint every EMBED_CHECKPOINT_EVERY records
        if (i + batch_size) % config.EMBED_CHECKPOINT_EVERY == 0:
            ckpt_path = INDEX_DIR / "text_embed_checkpoint.npy"
            np.save(str(ckpt_path), np.vstack(all_vecs))
            logger.info(f"  Checkpoint saved at batch {i}")

    return np.vstack(all_vecs).astype(np.float32)


def build_bm25(chunks: list[dict]) -> BM25Okapi:
    """Build BM25 index from chunk texts."""
    logger.info("Building BM25 index ...")
    tokenized = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenized)


def try_qdrant_upsert(chunks: list[dict], vectors: np.ndarray) -> bool:
    """Try to upsert into Qdrant if it's available. Returns success flag."""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct, Distance, VectorParams

        client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT, timeout=3)
        # Quick availability check
        client.get_collections()

        # Create collection if needed
        existing = [c.name for c in client.get_collections().collections]
        if config.QDRANT_COLLECTION_TEXT not in existing:
            client.create_collection(
                collection_name=config.QDRANT_COLLECTION_TEXT,
                vectors_config=VectorParams(size=config.TEXT_EMBEDDING_DIM, distance=Distance.COSINE),
            )

        logger.info("Qdrant available — upserting text vectors ...")
        batch_size = 256
        for i in tqdm(range(0, len(chunks), batch_size), desc="Qdrant upsert"):
            batch_chunks = chunks[i:i + batch_size]
            batch_vecs = vectors[i:i + batch_size]
            points = [
                PointStruct(id=i + j, vector=vec.tolist(), payload=chunk)
                for j, (chunk, vec) in enumerate(zip(batch_chunks, batch_vecs))
            ]
            client.upsert(collection_name=config.QDRANT_COLLECTION_TEXT, points=points)
        
        count = client.count(collection_name=config.QDRANT_COLLECTION_TEXT).count
        logger.info(f"Qdrant upsert complete: {count} points in text_chunks")
        return True

    except Exception as e:
        logger.info(f"Qdrant not available — skipping Qdrant upsert ({type(e).__name__}: {str(e)[:100]})")
        return False


def main():
    parser = argparse.ArgumentParser(description="Build M2a text index")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of chunks (for smoke test)")
    args = parser.parse_args()

    setup_logging()
    ensure_dirs()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    logger.info("=" * 60)
    logger.info("M2a Text Indexing Pipeline")
    if args.limit:
        logger.info(f"  *** SMOKE TEST MODE: limit={args.limit} ***")
    logger.info("=" * 60)

    # ─── Step 1: Load corpus ────────────────────────────────────
    chunks = load_corpus(limit=args.limit)
    n = len(chunks)

    # ─── Step 2: Encode texts ───────────────────────────────────
    embedder = TextEmbedder()
    vectors = encode_texts(chunks, embedder)
    logger.info(f"Encoding done: shape={vectors.shape}, dtype={vectors.dtype}")

    # Save raw vectors for Kaggle/reuse
    np.save(str(INDEX_DIR / "text_vectors.npy"), vectors)
    logger.info(f"Raw vectors saved to {INDEX_DIR / 'text_vectors.npy'}")

    # ─── Step 3: Build FAISS index ──────────────────────────────
    faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
    meta = [
        {
            "chunk_id": c.get("chunk_id", ""),
            "parent_global_id": c.get("parent_global_id", ""),
            "global_id": c.get("parent_global_id", ""),
            "dataset": c.get("dataset", ""),
            "split": c.get("split", ""),
            "text": c.get("text", ""),
            "image_path": c.get("image_path"),
            "char_start": c.get("char_start"),
            "char_end": c.get("char_end"),
        }
        for c in chunks
    ]
    faiss_idx.build_from_vectors(vectors, meta)
    faiss_idx.save(FAISS_INDEX_PATH, FAISS_META_PATH)

    # ─── Step 4: Build BM25 ─────────────────────────────────────
    bm25 = build_bm25(chunks)
    with open(BM25_PICKLE_PATH, "wb") as f:
        pickle.dump(bm25, f)
    logger.info(f"BM25 saved to {BM25_PICKLE_PATH}")

    # ─── Step 5: Try Qdrant ─────────────────────────────────────
    qdrant_ok = try_qdrant_upsert(chunks, vectors)

    # ─── Step 6: Save stats ─────────────────────────────────────
    elapsed = time.time() - start
    stats = {
        "pipeline": "M2a_text_indexing",
        "elapsed_seconds": round(elapsed, 1),
        "chunks_indexed": n,
        "embedding_model": embedder.model_name,
        "vector_dim": config.TEXT_EMBEDDING_DIM,
        "faiss_index": str(FAISS_INDEX_PATH),
        "bm25_index": str(BM25_PICKLE_PATH),
        "qdrant_upserted": qdrant_ok,
        "limit_mode": args.limit is not None,
    }
    report_path = config.REPORTS_DIR / "m2_index_stats.json"
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"M2a Text Indexing DONE in {elapsed:.1f}s")
    logger.info(f"  Chunks indexed : {n}")
    logger.info(f"  FAISS index    : {FAISS_INDEX_PATH}")
    logger.info(f"  BM25 index     : {BM25_PICKLE_PATH}")
    logger.info(f"  Qdrant         : {'OK' if qdrant_ok else 'SKIPPED (not running)'}")
    logger.info(f"  Report         : {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
