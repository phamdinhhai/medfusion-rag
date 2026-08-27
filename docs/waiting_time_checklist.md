# M2/M3 Waiting-Time Checklist & Notices

Tài liệu này ghi lại các việc có thể làm trong lúc chờ Kaggle tạo `text_vectors.npy`,
kèm notice để tránh sai bước khi import/evaluate.

---

## Checklist đã hoàn thành trong lúc chờ Kaggle

### Retrieval / Eval Readiness
- [x] Centralize ID mapping ở `src/eval/id_mapping.py`.
- [x] Sửa dense/hybrid eval dùng ID mapping đã correct.
- [x] Tạo CLI smoke-test retrieval: `scripts/search_text_cli.py`.
- [x] Test BM25 CLI chạy thành công.
- [x] Tạo validator cho `text_vectors.npy`: `scripts/validate_text_vectors.py`.
- [x] Tạo image FAISS import script: `scripts/import_image_vectors_build_faiss.py`.

### Eval Coverage
- [x] Tạo `scripts/build_pathvqa_eval_cases.py`.
- [x] Sinh 50 PathVQA cases:
  - `eval_data/pathvqa_eval_cases.json`
  - `eval_data/eval_cases_with_pathvqa.json`

### Agent Readiness
- [x] Nâng cấp rule-based query classifier.
- [x] Cải thiện citation binder:
  - auto extract `record_id`
  - clip `text_span`
  - validate citation IDs against retrieved candidates
- [x] Tạo agent smoke test: `scripts/run_agent_smoke.py`.
- [x] Agent smoke test pass với dummy text/image retrievers.

---

## Notices quan trọng

> [!IMPORTANT]
> Sau khi Kaggle xong, **không import FAISS ngay**. Hãy validate vector trước.

```bash
python scripts/validate_text_vectors.py --vectors path/to/text_vectors.npy
```

> [!WARNING]
> Nếu `text_vectors.npy` không có shape `(114860, 768)`, không được import.
> Sai row order hoặc sai dim sẽ làm toàn bộ dense retrieval metric sai.

> [!IMPORTANT]
> Sau khi validate pass mới build FAISS:

```bash
python scripts/import_vectors_build_faiss.py --vectors path/to/text_vectors.npy
```

> [!NOTE]
> `run_m2_baseline_eval.py` hiện đã dùng corrected ID mapping, nên sẽ không còn lỗi
> false miss ở `mimic_cxr` do `train -> main` mismatch.

> [!WARNING]
> BM25 baseline rất mạnh trên `medqa`, `vqa_rad`, `mimic_cxr` nhưng yếu trên `bioasq`.
> Vì vậy metric quan trọng nhất sau khi có FAISS là xem dense/hybrid có cải thiện BioASQ hay không.

---

## Lệnh cần chạy ngay khi Kaggle trả `text_vectors.npy`

### 1. Validate vector
```bash
python scripts/validate_text_vectors.py --vectors path/to/text_vectors.npy
```

Expected:
- row count = `114860`
- dim = `768`
- dtype floating
- no NaN/Inf sample

### 2. Build FAISS text index
```bash
python scripts/import_vectors_build_faiss.py --vectors path/to/text_vectors.npy
```

Expected output:
- `pipeline_output/indexes/text_faiss.index`
- `pipeline_output/indexes/text_meta.jsonl`

### 3. Run dense/hybrid baseline
```bash
python scripts/run_m2_baseline_eval.py
```

Expected report:
- `reports/m2_baseline.json`

### 4. Manual smoke test
```bash
python scripts/search_text_cli.py --query "What findings suggest pneumonia?" --method dense --top-k 5
python scripts/search_text_cli.py --query "What findings suggest pneumonia?" --method hybrid --top-k 5
```

---

## Current BM25 Corrected Baseline

| Dataset | Recall@5 | Precision@5 | MRR |
|---|---:|---:|---:|
| medqa | 1.0000 | 0.2000 | 1.0000 |
| bioasq | 0.1200 | 0.0240 | 0.0373 |
| vqa_rad | 1.0000 | 0.2000 | 0.9347 |
| mimic_cxr | 1.0000 | 0.2000 | 0.9800 |
| **Overall** | **0.7284** | **0.1457** | **0.6849** |

---

## Checklist sau khi dense text đã validate

- [x] Validate `text_vectors.npy`.
  - Shape: `(114860, 768)`
  - dtype: `float32`
  - row count matches `unified_corpus.jsonl`
- [x] Import `text_vectors.npy` thành FAISS.
  - `pipeline_output/indexes/text_faiss.index`
  - `pipeline_output/indexes/text_meta.jsonl`
- [x] Run dense-only eval.
- [x] Run hybrid RRF eval.
- [x] Compare BM25 vs dense vs hybrid overall.

### M2 Text Retrieval Results

| Method | Recall@5 | Precision@5 | MRR | Status |
|---|---:|---:|---:|---|
| BM25-only | 0.7284 | 0.1457 | 0.6849 | baseline |
| Dense-only BGE/FAISS | 0.7407 | 0.1481 | 0.6854 | PASS |
| Hybrid RRF | 0.7222 | 0.1444 | 0.6758 | NOT BETTER |

> [!IMPORTANT]
> Dense-only đã đạt target `Recall@5 > 0.5`, nhưng Hybrid RRF mặc định chưa tốt hơn Dense.
> Cần phân tích per-dataset và tuning RRF/candidate pool trước khi chốt hybrid architecture.

### Hybrid tuning diagnosis
- [x] Run per-dataset eval: `scripts/run_m2_text_eval_by_dataset.py`

| Method | bioasq R@5 | medqa R@5 | mimic_cxr R@5 | vqa_rad R@5 | Overall R@5 |
|---|---:|---:|---:|---:|---:|
| BM25-only | 0.1200 | 1.0000 | 1.0000 | 1.0000 | 0.7284 |
| Dense-only diagnostic | 0.1000 | 1.0000 | 0.9600 | 0.9730 | 0.7099 |
| Hybrid RRF | 0.1400 | 1.0000 | 0.9600 | 0.9730 | 0.7222 |

> [!IMPORTANT]
> Official overall scores remain from `reports/m2_baseline.json`: Dense-only `0.7407`, BM25 `0.7284`, Hybrid `0.7222`.
> Per-dataset script is diagnostic; it shows the main pattern: Hybrid helps BioASQ slightly but hurts mimic/vqa_rad enough to lose overall.

### BioASQ failure analysis
- [x] Run `scripts/analyze_bioasq_failures.py`
- Report: `reports/bioasq_failure_analysis.json`

| Method | Recall@5 | Recall@20 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|
| Dense | 0.1000 | 0.2600 | 0.5400 | 0.7200 |
| BM25 | 0.0400 | 0.2400 | 0.3600 | 0.4400 |

> [!IMPORTANT]
> BioASQ gold evidence thường không nằm top-5 nhưng xuất hiện nhiều ở top-50/top-100 dense.
> Điều này cho thấy reranker hoặc larger candidate pool có thể cải thiện đáng kể BioASQ.

### Hybrid tuning TODO
- [ ] Inspect BioASQ failures and determine if eval gold text is semantically reachable.
- [ ] Try dataset-aware routing:
  - [ ] use BM25 for `medqa`, `mimic_cxr`, `vqa_rad` when query has high lexical overlap
  - [ ] use hybrid/dense fallback for `bioasq`
- [x] Try RRF candidate pool sweep:
  - pools: `20`, `50`, `100`
  - RRF_K: `10`, `30`, `60`, `100`
  - report: `reports/m2_hybrid_policy_sweep.json`

### Hybrid/Routing Sweep Result

| Policy | Recall@5 | Precision@5 | MRR | Note |
|---|---:|---:|---:|---|
| Official Dense-only | 0.7407 | 0.1481 | 0.6854 | best official score |
| Official BM25-only | 0.7284 | 0.1457 | 0.6849 | strongest simple baseline |
| Official Hybrid RRF | 0.7222 | 0.1444 | 0.6758 | not better |
| Dataset policy `bioasq=hybrid else BM25` | 0.7160 | 0.1432 | 0.6883 | better MRR, lower Recall |
| Best swept RRF `pool50_k10` | 0.7160 | 0.1432 | 0.6792 | lower than official dense |

> [!IMPORTANT]
> Current conclusion: do **not** force default RRF as final text policy.
> Keep Dense-only as official M2 PASS result, keep BM25 as a strong lexical fallback,
> and reserve Hybrid/Reranker work for BioASQ-focused improvement.

### Next Retrieval TODO
- [ ] Add optional reranker experiment for BioASQ top-50 dense candidates.
- [ ] Keep M2 text index accepted with Dense-only PASS.
- [ ] Move forward to image embedding / image FAISS while BioASQ reranker remains an improvement track.

---

## Checklist M3 gần nhất

- [x] Agent skeleton có bounded route.
- [x] Query classifier đủ tốt cho smoke test.
- [x] Citation binder an toàn hơn.
- [x] Extractive fallback synthesizer hoạt động.
- [x] Kết nối `AgentLoop` với retriever thật qua local FAISS+BM25 text retriever.
  - `HybridTextRetriever` now loads `pipeline_output/indexes/text_faiss.index` when available.
  - BM25 can load `pipeline_output/indexes/bm25.pkl` instead of rebuilding.
- [x] Add safe text fallback when query is classified as image/both but image retriever is not available.
- [x] Add real local text-agent demo: `scripts/run_agent_text_demo.py`.
- [x] Validate demo:
  - Query: `What findings suggest pneumonia in chest xray?`
  - Route: `CLASSIFY modality=image intent=image_finding -> ACTION text_search_fallback`
  - Returned grounded mimic_cxr citations.
- [x] Kết nối image retriever thật sau khi image FAISS có sẵn.
  - `ImageRetriever` now prefers `pipeline_output/indexes/image_faiss.index`.
  - Falls back to Qdrant image collection if local FAISS is not present.
  - Pending actual image vectors before full validation.
- [x] Tạo Streamlit demo route text-only trước.
  - App: `src/app/streamlit_app.py`
  - Run: `streamlit run src/app/streamlit_app.py --server.port 8501`
  - Health: `http://localhost:8501/_stcore/health` returns `200 ok`.
- [x] Add multimodal local demo CLI.
  - Script: `scripts/run_agent_multimodal_demo.py`
  - Text-to-image: `python scripts/run_agent_multimodal_demo.py --query "Find chest xray images with pneumonia"`
  - Image-to-image: `python scripts/run_agent_multimodal_demo.py --query "Find similar medical images" --image path/to/image.jpg`
- [ ] Sau đó mở route image/multimodal trong Streamlit UI.

## Image embedding/index readiness

- [x] Confirm `pipeline_output/image_manifest.jsonl` exists.
  - Rows: `48892`
  - Sample paths are Windows absolute paths, handled by Kaggle remapping.
- [x] Confirm `notebooks/kaggle_image_embedding.py` has Kaggle path remapping.
- [x] Add local image vector validator: `scripts/validate_image_vectors.py`.
- [x] Confirm image FAISS import script exists: `scripts/import_image_vectors_build_faiss.py`.
- [x] Update runbook: `docs/kaggle_image_embedding_runbook.md`.
- [x] Add local FAISS-backed `ImageRetriever` readiness.
- [x] Add multimodal AgentLoop demo CLI.
- [x] Run Kaggle image embedding.
- [x] Download `image_vectors.npy` and `image_meta_indexed.jsonl`.
  - `pipeline_output/image_vectors.npy`
  - `pipeline_output/image_meta_indexed.jsonl`
- [x] Validate downloaded image vectors.
  - Shape: `(48892, 512)`
  - dtype: `float32`
  - metadata rows: `48892`
  - sample norm: `1.0000`
  - Result: `Validation PASS`
- [x] Build local image FAISS.
  - `pipeline_output/indexes/image_faiss.index`
  - `pipeline_output/indexes/image_meta.jsonl`
  - index size: `48892`
- [x] Smoke-test multimodal route with real image FAISS.
  - Command: `python scripts/run_agent_multimodal_demo.py --query "Find chest xray images with pneumonia"`
  - Route: `CLASSIFY modality=image intent=image_finding -> ACTION image_search`
  - Result: returned image citations from local FAISS.

### Next M3 TODO
- [x] Mở route image/multimodal trong Streamlit UI.
  - App now loads both `HybridTextRetriever` and `ImageRetriever`.
  - Text queries use local text FAISS + BM25.
  - Image-oriented text queries use local image FAISS.
  - Uploaded images are saved temporarily and routed to image-to-image retrieval.
  - Syntax check: `python -m py_compile src/app/streamlit_app.py src/retrieval/image_retriever.py src/agent/agent_loop.py` PASS.
  - Streamlit health check PASS at `http://localhost:8502/_stcore/health`.
- [x] Add direct image-search smoke CLI/report if needed for benchmark traceability.
  - Script: `scripts/search_image_cli.py`
  - Command: `python scripts/search_image_cli.py --query "Find chest xray images with pneumonia" --top-k 5 --json-out reports/image_search_smoke.json`
  - Report: `reports/image_search_smoke.json`
  - Result: text-to-image FAISS search returned 5 image candidates.
  - Notice: one clearly relevant pneumonia image appears at rank 4, so reranking/filtering is still useful.
- [x] Consider improving text-to-image ranking quality for disease-specific queries such as pneumonia.
  - Added lightweight rule rerank in `src/retrieval/image_retriever.py`.
  - Uses larger FAISS candidate pool, disease/anatomy lexical boost, CXR boost, and negation penalty.
  - Before: clear pneumonia image was rank 4 in `reports/image_search_smoke.json`.
  - After: clear pneumonia image is rank 1 in `reports/image_search_smoke_reranked.json`.
  - Agent demo now cites pneumonia captions at ranks 1 and 3.

### PROJECT_GUIDE review next actions
- [x] Build image retrieval evaluator and create `reports/m2_image_retrieval_eval.json`.
  - Script: `scripts/run_m2_image_retrieval_eval.py`
  - Report: `reports/m2_image_retrieval_eval.json`
  - Eval cases: `163` image cases from `eval_data/eval_cases_with_pathvqa.json`
  - Overall: Recall@5 `0.2270`, Precision@5 `0.0454`, MRR `0.1434`
  - By dataset:
    - ROCO: Recall@5 `0.7000`, MRR `0.4433`
    - PathVQA: Recall@5 `0.0400`, MRR `0.0240`
    - VQA-RAD: Recall@5 `0.0000`
    - MIMIC-CXR: Recall@5 `0.0000`
  - Notice: ROCO caption retrieval is strong; VQA-RAD/PathVQA/MIMIC need dataset-aware routing/eval diagnosis because many queries are generic QA/report snippets rather than discriminative image captions.
- [x] Build `eval_cases_v2_full.json` with PathVQA, multi-hop, and fine-grained adversarial cases.
  - Script: `scripts/build_eval_cases_v2_full.py`
  - Output: `eval_data/eval_cases_v2_full.json`
  - Summary: `reports/eval_cases_v2_full_summary.json`
  - Total cases: `360`
  - PathVQA cases: `50` / required `>=30` PASS
  - Multi-hop cases: `20` / required `>=20` PASS
  - Fine-grained adversarial cases: `15` / required `>=15` PASS
  - Modalities: text `177`, image `163`, both `20`
- [x] Add concept/CUI filtering for ROCO-derived image queries.
  - Updated `src/retrieval/concept_filter.py` with explicit CUI extraction, term->CUI expansion from ROCO metadata, CUI overlap reranking, and direct CUI metadata lookup.
  - Wired into `src/retrieval/image_retriever.py` for text-to-image search.
  - Added smoke script: `scripts/run_concept_filter_smoke.py`.
  - Validation: query `Find ROCO concept images with C0041618` returns top-5 ROCO images with CUI overlap `C0041618`.
  - Regression: normal pneumonia query still returns `Chest radiograph showing right lower lobe pneumonia` at rank 1.
- [x] Add true multi-hop AgentLoop path: image search -> linked/caption text search -> synthesize.
  - Updated `src/agent/agent_loop.py` with bounded route: `ACTION image_search -> OBSERVE linked_text_candidates -> ACTION text_search_multihop`.
  - Updated `src/retrieval/hybrid_text.py` with `get_by_global_id()` exact linked-text lookup.
  - Added smoke demo: `scripts/run_agent_multihop_demo.py`.
  - Validation query: `For this chest X-ray, first retrieve the matching image and then use its linked report to determine whether pleural effusion is described.`
  - Result route: `CLASSIFY modality=image intent=comparison -> ACTION image_search -> OBSERVE linked_text_candidates=5 -> ACTION text_search_multihop`.
  - Tool calls used: `2`; citations include MIMIC-CXR image/report candidates mentioning pleural effusion.
- [x] Add M3 tests: single-hop text, single-hop image, multi-hop, fake citation rejection, circuit-breaker.
  - Script: `scripts/run_m3_agent_tests.py`
  - Report: `reports/m3_agent_tests.json`
  - Result: `5/5` PASS
  - Covered: text route, image route, multi-hop route, fake citation rejection, out-of-domain circuit breaker.
- [x] Prepare M4 ablation table and M5 report/slide/demo checklist.
  - Script: `scripts/build_m4_m5_summary.py`
  - M4 summary: `reports/m4_ablation_summary.md`
  - M5 checklist: `reports/m5_demo_checklist.md`
  - Machine-readable summary: `reports/m4_m5_summary.json`
  - Note: BiomedCLIP-vs-CLIP and document-vs-chunk remain marked `TODO` in the ablation summary because those require additional indexes/experiments.
  - Demo query runner: `scripts/run_m5_demo_queries.py`
  - Demo query results: `reports/m5_demo_query_results.json` (`5/5` PASS)
  - Final report draft: `reports/final_report_draft.md`
  - Slide deck outline: `reports/slide_deck_outline.md`
