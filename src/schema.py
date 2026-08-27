"""
schema.py — Core Pydantic schemas for the entire RAG pipeline.

All modules import from here to ensure a single source of truth
for data models across the pipeline.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────
# M1 — Data Pipeline Schemas
# ─────────────────────────────────────────────────────────────────

DatasetName = Literal["medqa", "bioasq", "vqa_rad", "pathvqa", "roco", "mimic_cxr"]
Modality = Literal["text_only", "image_qa", "image_caption", "report_image"]


class CanonicalRecord(BaseModel):
    """
    Unified schema for all 6 datasets after adapter processing.
    
    - `record_id` is unique within a single dataset, NOT globally unique.
    - `global_id` = f"{dataset}:{split}:{record_id}" — used as primary key
      throughout the pipeline (chunk, index, citation).
    """
    dataset: DatasetName
    split: str                                          # train / test / validation / main
    record_id: str                                      # unique within dataset
    global_id: str = ""                                 # computed: f"{dataset}:{split}:{record_id}"
    question: Optional[str] = None
    answer: Optional[str] = None
    text: str                                           # main content for chunking/embedding
    image_path: Optional[str] = None                    # absolute path to image on disk
    modality: Modality = "text_only"
    metadata: dict = Field(default_factory=dict)        # preserve original metadata (CUI etc.)

    def model_post_init(self, __context) -> None:
        """Auto-compute global_id if not set."""
        if not self.global_id:
            self.global_id = f"{self.dataset}:{self.split}:{self.record_id}"


class ChunkRecord(BaseModel):
    """
    A fine-grained text chunk derived from a CanonicalRecord.
    
    Each chunk has a unique `chunk_id` and tracks its span within
    the original text for citation purposes.
    """
    chunk_id: str                                       # unique identifier: f"{global_id}:chunk:{n}"
    parent_global_id: str                               # links back to CanonicalRecord.global_id
    dataset: DatasetName
    split: str
    text: str                                           # the chunk text
    char_start: int                                     # start char offset in original text
    char_end: int                                       # end char offset in original text
    modality: Modality = "text_only"
    image_path: Optional[str] = None                    # inherited from parent (for cross-modal linking)
    metadata: dict = Field(default_factory=dict)        # inherited metadata (CUI, etc.)


class ImageManifestRecord(BaseModel):
    """
    A record in the image manifest — one per image file.
    
    Links images to their parent text records for cross-modal retrieval.
    """
    global_id: str                                      # same as CanonicalRecord.global_id
    dataset: DatasetName
    split: str
    image_path: str                                     # absolute path on disk
    caption_or_qa_text: str = ""                        # question/caption text associated with image
    cui: list[str] = Field(default_factory=list)        # CUI codes if available (ROCO)
    linked_text_global_id: Optional[str] = None         # for mimic_cxr: link to text chunk(s)
    metadata: dict = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────
# M3 — Agent / Retrieval Schemas
# ─────────────────────────────────────────────────────────────────

class CandidateItem(BaseModel):
    """
    A single retrieval candidate returned by any tool.
    Carries full provenance for citation binding.
    """
    global_id: str
    dataset: DatasetName
    score: float
    text_snippet: Optional[str] = None
    image_path: Optional[str] = None
    cui: Optional[list[str]] = None
    chunk_id: Optional[str] = None                      # if from text retrieval
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class ToolResult(BaseModel):
    """
    Standardized return type from all agent tools.
    Agent loop only needs this contract — does not care about tool internals.
    """
    tool_name: str
    candidates: list[CandidateItem] = Field(default_factory=list)
    latency_ms: float = 0.0


class Citation(BaseModel):
    """
    A citation in the final answer — must trace back to a real retrieved candidate.
    """
    ref: int                                            # reference number in context [1], [2], ...
    global_id: str
    dataset: DatasetName
    record_id: str = ""
    image_path: Optional[str] = None
    text_span: Optional[str] = None                     # quoted text span from source


class AgentAnswer(BaseModel):
    """
    The final structured answer from the agent pipeline.
    """
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    tool_calls_used: int = 0
    route_log: list[str] = Field(default_factory=list)  # trace of agent states/decisions


class ClinicalAnswerFinding(BaseModel):
    """A normalized clinical finding claim in an answer."""
    finding: str
    status: Literal["supported", "uncertain", "unsupported", "contradicted"] = "supported"
    citations: list[int] = Field(default_factory=list)
    rationale: str = ""


class StructuredClinicalAnswer(BaseModel):
    """Strict answer schema used before rendering Vietnamese Markdown."""
    direct_answer: str
    supported_findings: list[ClinicalAnswerFinding] = Field(default_factory=list)
    uncertain_findings: list[ClinicalAnswerFinding] = Field(default_factory=list)
    unsupported_or_mismatched_evidence: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    safety_note: str = (
        "Đây là câu trả lời hỗ trợ truy xuất thông tin, không thay thế chẩn đoán của bác sĩ."
    )


# ─────────────────────────────────────────────────────────────────
# M4 — Evaluation Schemas
# ─────────────────────────────────────────────────────────────────

class EvalCase(BaseModel):
    """
    A single evaluation case from eval_cases_final.json or custom eval set.
    """
    query: str
    gold_text_id: Optional[str] = None                  # expected retrieval target
    gold_answer: Optional[str] = None                   # expected answer text
    query_language: str = "en"
    modality: str = "text"                              # text / image / multimodal
    dataset_hint: Optional[str] = None                  # which dataset this case is from
    dataset: Optional[str] = None
    task_type: Optional[str] = None
    image_path: Optional[str] = None                    # input image for multimodal queries
    expected_route: Optional[list[str]] = None          # for multi-hop eval cases
