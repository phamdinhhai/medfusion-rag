"""Fast offline smoke tests for the public MedFusion RAG repository."""

from __future__ import annotations

import json

from src.adapters.medqa_adapter import load as load_medqa
from src.agent.citation_binder import CitationBinder
from src.agent.query_classifier import QueryClassifier
from src.pipeline.chunk import Chunker
from src.pipeline.dedupe import Deduper
from src.schema import CandidateItem, CanonicalRecord, Citation


def _record(**overrides) -> CanonicalRecord:
    values = {
        "dataset": "medqa",
        "split": "train",
        "record_id": "case-1",
        "text": "A sufficiently detailed medical evidence passage for retrieval testing.",
        "modality": "text_only",
    }
    values.update(overrides)
    return CanonicalRecord(**values)


def test_schema_computes_stable_global_id() -> None:
    record = _record()
    assert record.global_id == "medqa:train:case-1"


def test_medqa_adapter_handles_null_text(tmp_path) -> None:
    source = tmp_path / "medqa.jsonl"
    source.write_text(
        json.dumps(
            {
                "record_id": "q-1",
                "split": "test",
                "text": None,
                "question": "Which treatment is appropriate?",
                "answer": "Use the evidence-based treatment.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = list(load_medqa(source))

    assert len(records) == 1
    assert records[0].global_id == "medqa:test:q-1"
    assert "Which treatment" in records[0].text
    assert "evidence-based treatment" in records[0].text


def test_chunker_preserves_provenance() -> None:
    chunks = Chunker().chunk(_record())

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "medqa:train:case-1:chunk:0"
    assert chunks[0].parent_global_id == "medqa:train:case-1"
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(chunks[0].text)


def test_deduper_removes_duplicate_chunk_ids() -> None:
    chunk = Chunker().chunk(_record())[0]
    deduper = Deduper()

    unique = deduper.dedupe([chunk, chunk.model_copy()])

    assert unique == [chunk]
    assert deduper.stats()["duplicates_removed"] == 1


def test_query_classifier_routes_medical_image_and_ood_queries() -> None:
    classifier = QueryClassifier()

    medical = classifier.classify("What opacity is visible on this chest x-ray?", has_image=True)
    out_of_domain = classifier.classify("What is the weather today?")

    assert medical.modality_hint == "both"
    assert medical.intent == "image_finding"
    assert out_of_domain.intent == "out_of_domain"


def test_citation_binder_rejects_hallucinated_source() -> None:
    candidate = CandidateItem(
        global_id="vqa_rad:test:sample-1",
        dataset="vqa_rad",
        score=0.91,
        text_snippet="The radiograph shows a focal opacity.",
    )
    real = Citation(ref=1, global_id=candidate.global_id, dataset="vqa_rad")
    fake = Citation(ref=2, global_id="vqa_rad:test:invented", dataset="vqa_rad")
    binder = CitationBinder()

    valid, errors = binder.validate([real], [candidate])
    fake_valid, fake_errors = binder.validate([fake], [candidate])

    assert valid is True
    assert errors == []
    assert fake_valid is False
    assert "not in retrieved context" in fake_errors[0]


def test_citation_auto_bind_extracts_record_id_and_clips_span() -> None:
    candidate = CandidateItem(
        global_id="bioasq:validation:record-7",
        dataset="bioasq",
        score=0.8,
        text_snippet="x" * 700,
    )

    citation = CitationBinder().auto_bind([candidate])[0]

    assert citation.record_id == "record-7"
    assert citation.text_span is not None
    assert len(citation.text_span) == 500
    assert citation.text_span.endswith("...")
