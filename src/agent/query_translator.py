"""
agent/query_translator.py — Vietnamese-to-English retrieval query rewrite.

The indexed corpora are mostly English. This module rewrites Vietnamese medical
queries into concise English retrieval queries before classification/retrieval.
It uses a deterministic medical dictionary fallback and can later be extended to
call an LLM/translation API.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.agent.llm_client import LLMClient


@dataclass
class TranslatedQuery:
    original_query: str
    retrieval_query: str
    source_lang: str
    target_lang: str
    translated: bool
    method: str


class QueryTranslator:
    """Lightweight Vietnamese medical query translator/rewrite layer."""

    def __init__(self):
        self.llm = LLMClient()

    VI_MARKERS = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
    TERM_MAP = {
        "x-quang ngực": "chest xray",
        "x quang ngực": "chest xray",
        "x-quang": "xray",
        "x quang": "xray",
        "ảnh": "images",
        "hình ảnh": "images",
        "tìm": "find",
        "cho tôi": "",
        "viêm phổi": "pneumonia",
        "tràn dịch màng phổi": "pleural effusion",
        "tràn khí màng phổi": "pneumothorax",
        "đông đặc": "consolidation",
        "phù phổi": "pulmonary edema",
        "xẹp phổi": "atelectasis",
        "tim to": "cardiomegaly",
        "bóng tim to": "cardiomegaly",
        "nốt phổi": "pulmonary nodule",
        "nốt": "nodule",
        "khối u": "mass tumor",
        "khối": "mass",
        "gãy xương": "fracture",
        "tổn thương": "lesion",
        "xuất huyết": "hemorrhage",
        "điều trị": "treatment",
        "triệu chứng": "symptoms",
        "chẩn đoán": "diagnosis",
        "báo cáo": "report",
        "mô tả": "describe",
        "có": "with",
        "không": "no",
        "bệnh nhân": "patient",
    }

    def detect_language(self, query: str) -> str:
        q = (query or "").lower()
        if any(ch in self.VI_MARKERS for ch in q):
            return "vi"
        vi_words = {"viem", "phoi", "benh", "dieu tri", "trieu chung", "chan doan"}
        return "vi" if any(w in q for w in vi_words) else "en"

    def translate_for_retrieval(self, query: str) -> TranslatedQuery:
        lang = self.detect_language(query)
        if lang != "vi":
            return TranslatedQuery(query, query, "en", "en", False, "identity")

        llm_rewrite = self._rewrite_with_llm(query)
        if llm_rewrite:
            return TranslatedQuery(
                original_query=query,
                retrieval_query=llm_rewrite,
                source_lang="vi",
                target_lang="en",
                translated=True,
                method="llm_medical_rewrite",
            )

        rewritten = query.lower()
        # Replace longer phrases first.
        for vi, en in sorted(self.TERM_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            rewritten = rewritten.replace(vi, en)
        rewritten = " ".join(rewritten.split())

        if not rewritten:
            rewritten = query
        return TranslatedQuery(
            original_query=query,
            retrieval_query=rewritten,
            source_lang="vi",
            target_lang="en",
            translated=rewritten != query,
            method="vi_medical_dictionary",
        )

    def _rewrite_with_llm(self, query: str) -> str | None:
        if not self.llm.is_available():
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "Translate/rewrite Vietnamese medical retrieval queries into concise English. "
                    "Preserve CUI codes, modality terms, disease names, and intent. "
                    "Do not answer the question. Return only the English retrieval query."
                ),
            },
            {"role": "user", "content": query},
        ]
        try:
            text = self.llm.generate(messages, temperature=0.0, max_tokens=120).text
            text = text.strip().strip('"')
            return text if text else None
        except Exception:
            return None
