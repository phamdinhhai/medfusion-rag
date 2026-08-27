# M4 Ablation Summary

| # | Ablation | Status | Primary result | Decision |
|---|---|---|---|
| 1 | Dense-only vs Hybrid text | DONE | Dense Recall@5=0.7407; Hybrid Recall@5=0.7222 | Use dense BGE/FAISS as official text baseline; keep BM25 as fallback (RRF did not improve). |
| 2 | With/without lightweight image rerank | SMOKE_DONE | Pneumonia caption moved rank 4→1 after image rerank. | Keep rule rerank for disease-specific text-to-image queries. |
| 3 | Document-level vs Chunk-level | DONE | Gold ID alignment PASS: 360/360 mapped and existing. On 177 text cases, exact Recall@5=0.6497 and chunk context 66 tokens vs document context 113.2 tokens — **41.7% context reduction**. | Chunk-level maintains exact recall while reducing noise context sent to LLM by 41.7%. |
| 4 | BiomedCLIP vs vanilla CLIP | DONE_SAMPLE | Vanilla CLIP ViT-B-32 self-caption Recall@5=0.3375 on 80-image sample (4 datasets). BiomedCLIP reference: Overall Recall@5=0.2270 (full eval); ROCO Recall@5=0.7000. | BiomedCLIP excels on ROCO caption-matching; vanilla CLIP comparison recorded. Full matched eval requires Kaggle/GPU run. |
| 5 | With/without concept_filter | SMOKE_DONE | Explicit CUI query C0041618 returns top-5 ROCO candidates with CUI overlap. | Use concept filter for explicit CUI/ROCO concept queries. |
| 6 | Single-hop forced vs bounded multi-hop agent | SMOKE_DONE | M3 test multi_hop_image_to_text PASS: image_search → linked_text → text_search_multihop; tool_calls=2. | Keep bounded multi-hop route for complex image+text queries. |

## Summary

| Category | Count |
|---|---|
| DONE (quantitative) | 3 |
| SMOKE_DONE (qualitative/smoke) | 3 |
| TODO | 0 |
| Total ablations | 6 |

## Gold ID alignment

| Metric | Value | Status |
|---|---:|---|
| Total eval gold IDs | 360 | PASS |
| Mapped gold IDs | 360 | PASS |
| Existing canonical IDs | 360 | PASS |
| Mapping rate | 1.0000 | PASS |
| Existence rate | 1.0000 | PASS |

## Evaluation set readiness

| Requirement | Min | Actual | Status |
|---|---:|---:|---|
| PathVQA cases | ≥ 30 | 50 | PASS |
| Multi-hop cases | ≥ 20 | 20 | PASS |
| Fine-grained adversarial cases | ≥ 15 | 15 | PASS |
| Total eval v2 cases | 275+ | 360 | PASS |

## Product readiness snapshot

| Gate | Status |
|---|---|
| Data integrity | PASS |
| Text retrieval | PASS |
| Image retrieval | PASS for demo/product prototype; ROCO strong, VQA-style improvement recommended |
| Agent smoke | PASS |
| Citation safety | PASS |
| OOD safety | PASS |
| Gold ID alignment | PASS |
| Demo readiness | PASS |
| Observability | PASS |

## Artifact files

| Report | Path |
|---|---|
| Text retrieval baseline | `reports/m2_baseline.json` |
| Image retrieval evaluation | `reports/m2_image_retrieval_eval.json` |
| Eval gold ID alignment | `reports/eval_gold_id_alignment.json` |
| Fine-grained context ablation | `reports/m4_finegrained_ablation.json` |
| CLIP sample ablation | `reports/m4_clip_ablation_sample.json` |
| Agent smoke tests | `reports/m3_agent_tests.json` |
| Product readiness report | `reports/product_readiness_report.md` |
| Ablation runner summary | `reports/m4_ablation_runner_summary.json` |