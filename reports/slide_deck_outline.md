# Medical Multimodal RAG Agent — Slide Deck Outline

## Slide 1 — Title

**Medical Multimodal Fine-grained RAG Agent with Citations**

- Text + image retrieval
- BiomedCLIP image search
- BGE text retrieval
- Bounded multimodal agent
- Citation-grounded answers

## Slide 2 — Motivation

- Medical QA needs grounded evidence.
- Medical images require visual retrieval, not only text search.
- Clinical reports contain negation and fine-grained findings.
- A safe RAG agent must cite retrieved sources and avoid hallucinated citations.

## Slide 3 — Dataset Coverage

- MedQA
- BioASQ
- VQA-RAD
- PathVQA
- ROCO
- MIMIC-CXR

Indexed artifacts:

- unified text corpus
- image manifest
- text FAISS + BM25
- image FAISS

## Slide 4 — System Architecture

```text
User Query / Optional Image
        |
QueryClassifier
        |
+-------+---------+----------------+
| Text route      | Image route     |
| BGE/BM25        | BiomedCLIP      |
+-------+---------+----------------+
        |
Concept filter / Disease rerank / Multi-hop
        |
AnswerSynthesizer + CitationBinder
        |
Grounded answer with citations
```

## Slide 5 — Text Retrieval

- BGE dense FAISS index.
- BM25 lexical fallback.
- Hybrid RRF tested but not selected as official baseline.

Metrics:

| Method | Recall@5 | MRR |
|---|---:|---:|
| Dense-only | 0.7407 | 0.6854 |
| BM25 | 0.7284 | 0.6849 |
| Hybrid RRF | 0.7222 | 0.6758 |

## Slide 6 — Image Retrieval

- BiomedCLIP vectors: `48,892 x 512`.
- FAISS image index.
- Text-to-image and image-to-image search.

Image retrieval results:

| Dataset | Recall@5 | MRR |
|---|---:|---:|
| ROCO | 0.7000 | 0.4433 |
| PathVQA | 0.0400 | 0.0240 |
| Overall | 0.2270 | 0.1434 |

## Slide 7 — Disease-specific Rerank

Problem:

- Pneumonia image was originally rank 4.
- Negative/clear lung captions ranked too high.

Solution:

- boost disease/anatomy terms,
- penalize negations,
- boost CXR markers.

Result:

- Pneumonia caption rank 4 → rank 1.

## Slide 8 — Concept/CUI Filter

Implemented for ROCO concept metadata.

Features:

- explicit CUI extraction,
- term-to-CUI expansion,
- CUI overlap rerank/filter,
- direct metadata lookup.

Demo query:

```text
Find ROCO concept images with C0041618
```

Result:

- top-5 ROCO candidates all overlap `C0041618`.

## Slide 9 — Bounded Multi-hop Agent

Route:

```text
image_search
-> linked_text_candidates
-> text_search_multihop
-> synthesize with citations
```

Demo query:

```text
For this chest X-ray, retrieve the matching image and use its linked report to determine whether pleural effusion is described.
```

Result:

- tool calls: 2
- MIMIC-CXR citations include pleural effusion reports.

## Slide 10 — Citation Safety

CitationBinder validates IDs against retrieved context.

Fake citation test:

```text
fake:main:not-real
```

Result:

```text
Citation global_id not in retrieved context
```

## Slide 11 — Evaluation Set v2

Total cases: 360

| Requirement | Count | Status |
|---|---:|---|
| PathVQA | 50 | PASS |
| Multi-hop | 20 | PASS |
| Fine-grained adversarial | 15 | PASS |

## Slide 12 — M3 Test Results

| Test | Status |
|---|---|
| Single-hop text | PASS |
| Single-hop image | PASS |
| Multi-hop image-to-text | PASS |
| Fake citation rejection | PASS |
| Circuit breaker | PASS |

Overall: `5/5 PASS`.

## Slide 13 — Live Demo Plan

1. Text QA.
2. Pneumonia image retrieval.
3. ROCO CUI concept retrieval.
4. Multi-hop pleural effusion query.
5. Out-of-domain circuit breaker.

## Slide 14 — Limitations

- Vanilla CLIP ablation not yet built.
- Document-level vs chunk-level ablation not yet quantified.
- VQA-RAD/PathVQA image QA needs query rewriting.
- Current answer synthesis is extractive fallback.

## Slide 15 — Conclusion

Delivered:

- local text and image indexes,
- BiomedCLIP image retrieval,
- disease rerank,
- concept/CUI filtering,
- bounded multi-hop route,
- citation guardrail,
- M3 tests,
- M4/M5 reports and demo queries.
