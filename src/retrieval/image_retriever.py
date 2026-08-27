"""
retrieval/image_retriever.py — Image retrieval tool.

Supports:
- text-to-image: encode query text using BiomedCLIP text tower
- image-to-image: encode input image using BiomedCLIP image tower

Local-first behavior:
- Prefer pipeline_output/indexes/image_faiss.index when available.
- Fall back to Qdrant image collection if no local FAISS image index exists.
"""
from __future__ import annotations

import logging
import re
import time

import numpy as np

import config
from src.schema import CandidateItem, ToolResult
from src.indexing.qdrant_manager import QdrantManager
from src.indexing.image_embedder import ImageEmbedder
from src.indexing.faiss_index import FaissImageIndex
from src.retrieval.concept_filter import ConceptFilter
from src.retrieval.region_proposer import GridRegionProposer, RegionPatch
from src.agent.evidence_quality import EvidenceQualityAnalyzer
from src.retrieval.image_anatomy import ImageAnatomyClassifier

logger = logging.getLogger(__name__)


class ImageRetriever:
    """Image retriever with local FAISS preference and Qdrant fallback."""

    def __init__(self, use_faiss: bool = True):
        self.use_faiss = use_faiss
        self.qdrant = QdrantManager()
        self.embedder = ImageEmbedder()
        self.faiss_idx: FaissImageIndex | None = None
        self.concept_filter = ConceptFilter()
        self.region_proposer = GridRegionProposer()
        self.evidence_quality = EvidenceQualityAnalyzer()
        self.anatomy_classifier = ImageAnatomyClassifier()
        self.index_dir = config.PIPELINE_OUTPUT_DIR / "indexes"

    def load_faiss(self) -> bool:
        """Load local image FAISS index if it has been built."""
        if not self.use_faiss:
            return False
        if self.faiss_idx is not None:
            return True

        index_path = self.index_dir / "image_faiss.index"
        meta_path = self.index_dir / "image_meta.jsonl"
        if not index_path.exists() or not meta_path.exists():
            return False

        self.faiss_idx = FaissImageIndex(dim=config.IMAGE_EMBEDDING_DIM)
        self.faiss_idx.load(index_path, meta_path)
        logger.info("FAISS image index loaded: %s vectors", self.faiss_idx.size)
        return True

    def search_by_text(
        self,
        query: str,
        top_k: int = 5,
        dataset_hint: str | None = None,
        expand_k: int | None = None,
    ) -> ToolResult:
        start = time.time()
        explicit_cuis = self.concept_filter.extract_cuis(query)
        if explicit_cuis:
            concept_candidates = self.concept_filter.candidates_for_cuis(explicit_cuis, top_k)
            if concept_candidates:
                return ToolResult(
                    tool_name="image_search_text_concept_filter",
                    candidates=concept_candidates,
                    latency_ms=(time.time() - start) * 1000,
                )

        qvec = self.embedder.encode_texts([query])[0]
        # Retrieve a larger pool first, then apply lightweight dataset/lexical/
        # negation reranking. This improves VQA-style text-to-image queries
        # without changing the underlying BiomedCLIP/FAISS index.
        pool_k = expand_k or max(top_k * 8, 50)
        candidates = self._search_vector(qvec, pool_k)
        candidates = self._rerank_text_to_image(query, candidates, top_k, dataset_hint=dataset_hint)
        tool_name = "image_search_text_dataset_aware" if dataset_hint else "image_search_text"
        return ToolResult(
            tool_name=tool_name,
            candidates=candidates,
            latency_ms=(time.time() - start) * 1000,
        )

    def _rerank_text_to_image(
        self,
        query: str,
        candidates: list[CandidateItem],
        top_k: int,
        dataset_hint: str | None = None,
    ) -> list[CandidateItem]:
        """Lightweight dataset/disease/anatomy-aware rerank for text-to-image retrieval."""
        terms = self._query_terms(query)
        query_tokens = self._content_tokens(query)

        ranked: list[tuple[float, CandidateItem]] = []
        for cand in candidates:
            text = (cand.text_snippet or "").lower()
            score = float(cand.score)

            if dataset_hint:
                if cand.dataset == dataset_hint:
                    score += 0.18
                else:
                    score -= 0.08

            matched_terms = [term for term in terms if term in text]
            if matched_terms:
                # Small additive boost, enough to move clearly caption-matched images
                # above semantically close but clinically negative/noisy images.
                score += 0.035 + 0.015 * min(len(matched_terms), 3)

            cand_tokens = self._content_tokens(text)
            if query_tokens and cand_tokens:
                overlap = len(query_tokens & cand_tokens)
                score += min(0.09, 0.018 * overlap)

            # VQA-RAD/PathVQA captions in the manifest are often stored as
            # "question — answer". Exact/near question matching is a legitimate
            # metadata signal for VQA-style image retrieval and helps avoid
            # selecting visually similar but question-mismatched images.
            question_similarity = self._vqa_question_similarity(query, text)
            if cand.dataset in {"vqa_rad", "pathvqa"} and question_similarity >= 0.72:
                score += 0.16 * question_similarity
            elif cand.dataset in {"vqa_rad", "pathvqa"} and question_similarity >= 0.55:
                score += 0.07 * question_similarity

            if self._has_positive_disease_terms(terms) and self._has_negation(text):
                score -= 0.030
            if matched_terms and self._has_negated_query_term(text, matched_terms):
                score -= 0.070
            if self._has_positive_disease_terms(terms) and self._looks_normal_or_no_acute(text):
                score -= 0.045

            # Prefer CXR/radiograph captions for chest x-ray queries.
            if any(t in terms for t in {"chest", "xray", "x-ray", "radiograph", "ngực", "x quang", "x-quang"}):
                if any(marker in text for marker in ("chest", "x-ray", "xray", "radiograph", "cxr", "ngực", "phổi")):
                    score += 0.020

            cand.score = score
            ranked.append((score, cand))

        ranked.sort(key=lambda x: x[0], reverse=True)
        reranked = [cand for _, cand in ranked]
        return self.concept_filter.rerank_candidates(query, reranked, top_k)

    _STOPWORDS = {
        "the", "a", "an", "is", "are", "of", "in", "on", "with", "to", "and", "or", "does", "do",
        "this", "that", "there", "any", "image", "show", "shows", "xray", "x", "ray", "radiograph",
        "có", "không", "ảnh", "hình", "phim", "này", "và", "của", "trên", "trong",
    }

    @classmethod
    def _content_tokens(cls, text: str) -> set[str]:
        normalized = text.lower().replace("-", " ")
        tokens = []
        for raw in normalized.replace("?", " ").replace(",", " ").replace(".", " ").split():
            token = raw.strip(";:()[]{}!")
            if len(token) < 3 or token in cls._STOPWORDS:
                continue
            tokens.append(token)
        return set(tokens)

    @classmethod
    def _normalized_question_tokens(cls, text: str) -> set[str]:
        question = re.split(r"\s*(?:—|�|--|answer/finding:|answer:)\s*", text.lower(), maxsplit=1)[0]
        return cls._content_tokens(question)

    @classmethod
    def _vqa_question_similarity(cls, query: str, candidate_text: str) -> float:
        query_tokens = cls._normalized_question_tokens(query)
        cand_tokens = cls._normalized_question_tokens(candidate_text)
        if not query_tokens or not cand_tokens:
            return 0.0
        overlap = len(query_tokens & cand_tokens)
        return overlap / max(len(query_tokens), len(cand_tokens))

    @staticmethod
    def _query_terms(query: str) -> set[str]:
        q = query.lower().replace("-", " ")
        known_terms = {
            "pneumonia", "consolidation", "effusion", "pleural effusion",
            "edema", "pulmonary edema", "pneumothorax", "atelectasis",
            "cardiomegaly", "opacity", "opacities", "nodule", "mass",
            "fracture", "lesion", "tumor", "tumour", "hemorrhage",
            "chest", "xray", "x-ray", "radiograph", "ct", "mri",
            # Vietnamese medical synonyms used in demo/user queries.
            "viêm phổi", "đông đặc", "thâm nhiễm", "mờ phổi",
            "tràn dịch màng phổi", "dịch màng phổi",
            "tràn khí màng phổi", "khí màng phổi",
            "xẹp phổi", "phù phổi", "sung huyết phổi",
            "tim to", "bóng tim lớn", "gãy xương", "chấn thương",
            "khối u", "u phổi", "nốt phổi", "xuất huyết",
            "phổi", "ngực", "x quang", "x-quang",
        }
        terms = {term for term in known_terms if term.replace("-", " ") in q or term in q}
        if "x ray" in q or "xray" in q:
            terms.update({"xray", "x-ray", "radiograph"})
        return terms

    @staticmethod
    def _has_positive_disease_terms(terms: set[str]) -> bool:
        disease_terms = {
            "pneumonia", "consolidation", "effusion", "pleural effusion",
            "edema", "pulmonary edema", "pneumothorax", "atelectasis",
            "cardiomegaly", "opacity", "opacities", "nodule", "mass",
            "fracture", "lesion", "tumor", "tumour", "hemorrhage",
            "viêm phổi", "đông đặc", "thâm nhiễm", "mờ phổi",
            "tràn dịch màng phổi", "dịch màng phổi",
            "tràn khí màng phổi", "khí màng phổi", "xẹp phổi",
            "phù phổi", "sung huyết phổi", "tim to", "bóng tim lớn",
            "gãy xương", "chấn thương", "khối u", "u phổi", "nốt phổi", "xuất huyết",
        }
        return bool(terms & disease_terms)

    @staticmethod
    def _has_negation(text: str) -> bool:
        negation_markers = (
            " no ", "without", "negative for", "no evidence", "no focal",
            "no acute", "clear lungs", "not seen", "absent", "exclude",
            "không thấy", "không có", "chưa thấy", "không ghi nhận", "loại trừ",
        )
        padded = f" {text.lower()} "
        return any(marker in padded for marker in negation_markers)

    @classmethod
    def _has_negated_query_term(cls, text: str, matched_terms: list[str]) -> bool:
        padded = f" {text.lower()} "
        neg_markers = ("no", "without", "negative for", "không", "chưa thấy", "không ghi nhận")
        for term in matched_terms:
            idx = padded.find(term)
            if idx == -1:
                continue
            window = padded[max(0, idx - 32): idx + len(term) + 16]
            if any(marker in window for marker in neg_markers):
                return True
        return False

    @classmethod
    def _looks_normal_or_no_acute(cls, text: str) -> bool:
        lowered = text.lower()
        return any(
            marker in lowered
            for marker in (
                "no acute", "normal", "clear lungs", "unremarkable",
                "không thấy", "bình thường", "không có bất thường",
            )
        )

    def search_by_image(self, image_path: str, top_k: int = 5) -> ToolResult:
        return self.search_by_image_region_aware(image_path, top_k=top_k)

    def search_by_image_with_query(self, image_path: str, query: str, top_k: int = 5) -> ToolResult:
        """Image-to-image retrieval followed by query-aware clinical reranking.

        The image vector search still provides visual similarity. The query then
        adjusts the candidate order so generic chest X-ray questions prefer lung
        evidence, pneumothorax questions can still surface pneumothorax, and
        fracture/trauma questions are not incorrectly suppressed.
        """
        start = time.time()
        pool = self.search_by_image_region_aware(image_path, top_k=max(top_k * 4, 20))
        quality = self.evidence_quality.rerank_and_filter(query, pool.candidates, "both", top_k=top_k)
        return ToolResult(
            tool_name="image_search_image_query_aware",
            candidates=[self.anatomy_classifier.annotate_candidate(c) for c in quality.candidates],
            latency_ms=pool.latency_ms + (time.time() - start) * 1000,
        )

    def search_by_image_region_aware(self, image_path: str, top_k: int = 5) -> ToolResult:
        """Search using full image + deterministic patches, then aggregate to image-level hits."""
        start = time.time()
        with self.region_proposer.temporary_patches(image_path) as tmpdir:
            patches = self.region_proposer.create_patch_files(image_path, tmpdir)
            patch_paths = [p.image_path for p in patches]
            vectors = self.embedder.encode_images(patch_paths)
            per_region: list[tuple[RegionPatch, list[CandidateItem]]] = []
            for patch, vec in zip(patches, vectors):
                per_region.append((patch, self._search_vector(vec, max(top_k * 3, 15))))
            candidates = self._aggregate_region_results(per_region, top_k)
        return ToolResult(
            tool_name="image_search_image_region_aware",
            candidates=candidates,
            latency_ms=(time.time() - start) * 1000,
        )

    @staticmethod
    def _aggregate_region_results(per_region: list[tuple[RegionPatch, list[CandidateItem]]], top_k: int) -> list[CandidateItem]:
        best: dict[str, CandidateItem] = {}
        region_hits: dict[str, list[str]] = {}
        for patch, hits in per_region:
            for rank, cand in enumerate(hits, 1):
                # Slightly discount non-full crops but reward repeated support across regions.
                score = float(cand.score) + 1.0 / (100 + rank)
                if patch.region_id != "full":
                    score -= 0.005
                prev = best.get(cand.global_id)
                if prev is None or score > float(prev.score):
                    clone = cand.model_copy(deep=True)
                    clone.score = score
                    best[cand.global_id] = clone
                label = GridRegionProposer.anatomical_proxy_label(patch.region_id)
                region_hits.setdefault(cand.global_id, []).append(f"{label}/{patch.region_id}:{patch.bbox_xyxy}")

        adjusted: list[CandidateItem] = []
        for cand in best.values():
            hits = region_hits.get(cand.global_id, [])
            text = (cand.text_snippet or "").lower()
            has_full_match = any(hit.startswith("full:") for hit in hits)
            support_count = len(hits)
            score = float(cand.score) + 0.003 * support_count

            # Important for uploaded chest X-rays: grid crops around the shoulders can
            # visually match clavicle/glenohumeral ROCO images even when the actual
            # clinical finding is in the lung fields. Penalize those patch-only
            # shoulder/clavicle hits so the full chest-radiograph evidence surfaces.
            shoulder_noise_terms = (
                "clavicle",
                "glenoid",
                "glenohumeral",
                "humeral head",
                "shoulder",
                "acromioclavicular",
                "fracture of clavicle",
            )
            chest_terms = (
                "chest",
                "chest radiograph",
                "chest radiography",
                "cxr",
                "lung",
                "lungs",
                "pneumonia",
                "airspace opacity",
                "opacity",
                "consolidation",
                "infiltrate",
                "pleural effusion",
            )
            if not has_full_match and any(term in text for term in shoulder_noise_terms):
                score -= 0.080
            if has_full_match and any(term in text for term in chest_terms):
                score += 0.030
            if any(term in text for term in ("pneumonia", "airspace opacity", "consolidation", "infiltrate")):
                score += 0.035

            cand.score = score
            adjusted.append(cand)

        ranked = sorted(adjusted, key=lambda c: float(c.score), reverse=True)
        for cand in ranked:
            regions = region_hits.get(cand.global_id, [])[:5]
            if regions:
                prefix = "Region-aware match evidence: " + "; ".join(regions)
                cand.text_snippet = f"{prefix}\n{cand.text_snippet or ''}".strip()
        return [ImageAnatomyClassifier().annotate_candidate(c) for c in ranked[:top_k]]

    def _search_vector(self, qvec: np.ndarray, top_k: int) -> list[CandidateItem]:
        if self.load_faiss():
            return self._search_vector_faiss(qvec, top_k)
        return self._search_vector_qdrant(qvec.tolist(), top_k)

    def _search_vector_faiss(self, qvec: np.ndarray, top_k: int) -> list[CandidateItem]:
        results = self.faiss_idx.search(qvec, top_k=top_k) if self.faiss_idx else []
        items = []
        for meta, score in results:
            items.append(CandidateItem(
                global_id=meta.get("global_id", meta.get("parent_global_id", "")),
                dataset=meta.get("dataset", "roco"),
                score=float(score),
                text_snippet=meta.get("caption_or_qa_text") or meta.get("text"),
                image_path=meta.get("image_path"),
                cui=meta.get("cui", []),
            ))
        return items

    def _search_vector_qdrant(self, qvec: list[float], top_k: int) -> list[CandidateItem]:
        results = self.qdrant.client.search(
            collection_name=config.QDRANT_COLLECTION_IMAGES,
            query_vector=qvec,
            limit=top_k,
        )
        items = []
        for r in results:
            p = r.payload or {}
            items.append(CandidateItem(
                global_id=p.get("global_id", ""),
                dataset=p.get("dataset", "roco"),
                score=float(r.score),
                text_snippet=p.get("caption_or_qa_text") or p.get("text"),
                image_path=p.get("image_path"),
                cui=p.get("cui", []),
            ))
        return items
