"""
retrieval/hybrid_text.py — Hybrid dense + sparse text retrieval.

Pipeline:
  1. Dense search from Qdrant text_chunks
  2. Sparse BM25 search over local corpus
  3. Reciprocal Rank Fusion (RRF)
  4. Return CandidateItem list for agent tool contract
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from rank_bm25 import BM25Okapi

import config
from src.schema import CandidateItem, ToolResult
from src.indexing.qdrant_manager import QdrantManager
from src.indexing.text_embedder import TextEmbedder
from src.indexing.faiss_index import FaissTextIndex
from src.retrieval.fine_grained_text import FineGrainedTextReranker

logger = logging.getLogger(__name__)


def rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class HybridTextRetriever:
    """Dense + BM25 retrieval with RRF fusion."""

    def __init__(self, corpus_path: Path | None = None, use_faiss: bool = True):
        self.corpus_path = corpus_path or config.UNIFIED_CORPUS_PATH
        self.qdrant = QdrantManager()
        self.embedder = TextEmbedder()
        self.chunks: list[dict] = []
        self.bm25 = None
        self.use_faiss = use_faiss
        self.faiss_idx: FaissTextIndex | None = None
        self.index_dir = config.PIPELINE_OUTPUT_DIR / "indexes"
        self.id_to_chunk: dict[str, dict] = {}
        self.fine_reranker = FineGrainedTextReranker()

    def load_bm25(self) -> None:
        """Load corpus into memory and build BM25 index."""
        if self.bm25 is not None:
            return
        bm25_pickle = self.index_dir / "bm25.pkl"
        if bm25_pickle.exists():
            import pickle
            with open(self.corpus_path, encoding="utf-8") as f:
                self.chunks = [json.loads(line) for line in f if line.strip()]
            self._build_id_map()
            with open(bm25_pickle, "rb") as f:
                self.bm25 = pickle.load(f)
            logger.info(f"BM25 loaded from pickle: {len(self.chunks)} chunks")
            return

        self.chunks = []
        with open(self.corpus_path, encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        tokenized = [c["text"].lower().split() for c in self.chunks]
        self._build_id_map()
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 built in-memory: {len(self.chunks)} chunks")

    def load_faiss(self) -> bool:
        """Load local FAISS text index if available."""
        if not self.use_faiss:
            return False
        if self.faiss_idx is not None:
            return True
        index_path = self.index_dir / "text_faiss.index"
        meta_path = self.index_dir / "text_meta.jsonl"
        if not index_path.exists() or not meta_path.exists():
            return False
        self.faiss_idx = FaissTextIndex(dim=config.TEXT_EMBEDDING_DIM)
        self.faiss_idx.load(index_path, meta_path)
        logger.info(f"FAISS text index loaded: {self.faiss_idx.size} vectors")
        return True

    def _build_id_map(self) -> None:
        self.id_to_chunk = {}
        for chunk in self.chunks:
            parent_id = chunk.get("parent_global_id")
            chunk_id = chunk.get("chunk_id")
            if parent_id and parent_id not in self.id_to_chunk:
                self.id_to_chunk[parent_id] = chunk
            if chunk_id:
                self.id_to_chunk[chunk_id] = chunk

    def get_by_global_id(self, global_id: str) -> CandidateItem | None:
        """Return an exact text candidate by parent global_id/chunk_id when available."""
        self.load_bm25()
        chunk = self.id_to_chunk.get(global_id)
        if not chunk:
            return None
        return CandidateItem(
            global_id=chunk.get("parent_global_id", global_id),
            dataset=chunk.get("dataset", "medqa"),
            score=1.0,
            text_snippet=chunk.get("text"),
            image_path=chunk.get("image_path"),
            chunk_id=chunk.get("chunk_id"),
            char_start=chunk.get("char_start"),
            char_end=chunk.get("char_end"),
        )

    def search(self, query: str, top_k: int = 5) -> ToolResult:
        """Search text chunks and return ToolResult."""
        import time
        start = time.time()
        dense = self._dense_search(query, top_k=config.RETRIEVAL_TOP_K_DENSE)
        sparse = self._sparse_search(query, top_k=config.RETRIEVAL_TOP_K_SPARSE)
        fused = self._rrf_fuse(dense, sparse)
        final = self.fine_reranker.rerank(query, fused, top_k=top_k)
        latency = (time.time() - start) * 1000
        return ToolResult(tool_name="text_search_fine_grained", candidates=final, latency_ms=latency)

    def _dense_search(self, query: str, top_k: int) -> list[CandidateItem]:
        if self.load_faiss():
            return self._dense_search_faiss(query, top_k)

        qvec = self.embedder.encode_one(query).tolist()
        results = self.qdrant.client.search(
            collection_name=config.QDRANT_COLLECTION_TEXT,
            query_vector=qvec,
            limit=top_k,
        )
        items = []
        for r in results:
            p = r.payload or {}
            items.append(CandidateItem(
                global_id=p.get("parent_global_id", p.get("global_id", "")),
                dataset=p.get("dataset", "medqa"),
                score=float(r.score),
                text_snippet=p.get("text"),
                image_path=p.get("image_path"),
                chunk_id=p.get("chunk_id"),
                char_start=p.get("char_start"),
                char_end=p.get("char_end"),
            ))
        return items

    def _dense_search_faiss(self, query: str, top_k: int) -> list[CandidateItem]:
        qvec = self.embedder.encode_one(query)
        results = self.faiss_idx.search(qvec, top_k=top_k) if self.faiss_idx else []
        items = []
        for meta, score in results:
            items.append(CandidateItem(
                global_id=meta.get("parent_global_id", meta.get("global_id", "")),
                dataset=meta.get("dataset", "medqa"),
                score=float(score),
                text_snippet=meta.get("text"),
                image_path=meta.get("image_path"),
                chunk_id=meta.get("chunk_id"),
                char_start=meta.get("char_start"),
                char_end=meta.get("char_end"),
            ))
        return items

    def _sparse_search(self, query: str, top_k: int) -> list[CandidateItem]:
        self.load_bm25()
        scores = self.bm25.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        items = []
        for idx in top_idx:
            c = self.chunks[idx]
            items.append(CandidateItem(
                global_id=c.get("parent_global_id", ""),
                dataset=c.get("dataset", "medqa"),
                score=float(scores[idx]),
                text_snippet=c.get("text"),
                image_path=c.get("image_path"),
                chunk_id=c.get("chunk_id"),
                char_start=c.get("char_start"),
                char_end=c.get("char_end"),
            ))
        return items

    def _rrf_fuse(self, dense: list[CandidateItem], sparse: list[CandidateItem]) -> list[CandidateItem]:
        score_map: dict[str, float] = {}
        item_map: dict[str, CandidateItem] = {}
        for rank, item in enumerate(dense, 1):
            key = item.chunk_id or item.global_id
            score_map[key] = score_map.get(key, 0.0) + rrf_score(rank, config.RRF_K)
            item_map[key] = item
        for rank, item in enumerate(sparse, 1):
            key = item.chunk_id or item.global_id
            score_map[key] = score_map.get(key, 0.0) + rrf_score(rank, config.RRF_K)
            item_map.setdefault(key, item)
        fused = []
        for key, score in sorted(score_map.items(), key=lambda kv: kv[1], reverse=True):
            item = item_map[key]
            item.score = score
            fused.append(item)
        return fused
