---
marp: true
theme: default
paginate: true
size: 16:9
---

# Medical Multimodal Fine-grained RAG Agent

## Hệ thống truy xuất tăng cường sinh câu trả lời y tế đa phương thức có trích dẫn

**Đồ án / Project Report Presentation**

---

# 1. Bối cảnh & vấn đề

- Dữ liệu y tế gồm nhiều dạng:
  - văn bản lâm sàng,
  - câu hỏi–đáp y sinh,
  - báo cáo X-quang,
  - ảnh y tế.
- LLM nếu dùng trực tiếp có rủi ro:
  - hallucination,
  - không kiểm soát nguồn,
  - khó truy vết bằng chứng,
  - không phù hợp khi yêu cầu độ chính xác y tế cao.
- RAG giúp giảm hallucination, nhưng RAG document-level vẫn dễ đưa nhiều ngữ cảnh nhiễu vào câu trả lời.

---

# 2. Mục tiêu của project

Xây dựng một chatbot/agent y tế có khả năng:

1. Nhận truy vấn văn bản hoặc truy vấn liên quan ảnh y tế.
2. Truy xuất bằng chứng từ nhiều bộ dữ liệu y khoa.
3. Kết hợp text retrieval và image retrieval.
4. Sinh câu trả lời có citation rõ ràng.
5. Kiểm soát hallucination bằng citation checker và evidence quality.
6. Đánh giá nghiêm ngặt accuracy/safety cho miền y tế.

---

# 3. Đóng góp chính

- Medical Multimodal Fine-grained RAG Agent local-first.
- Pipeline hợp nhất 6 bộ dữ liệu y tế.
- Text retrieval mức chunk với FAISS + BM25.
- Image retrieval với BiomedCLIP + FAISS.
- Evidence Quality Analyzer:
  - anatomy-aware,
  - finding-aware,
  - conflict-aware,
  - confidence-aware.
- Citation Binder/Checker chống citation giả.
- Bộ kiểm thử safety/accuracy y tế mở rộng.

---

# 4. Dữ liệu sử dụng

| Dataset | Loại dữ liệu | Vai trò |
|---|---|---|
| MedQA | Text QA | Hỏi đáp y khoa |
| BioASQ | Biomedical QA | Context y sinh dài |
| VQA-RAD | Image QA | Ảnh X-quang + câu hỏi |
| PathVQA | Pathology Image QA | Ảnh bệnh học |
| ROCO | Image-caption | Truy xuất ảnh theo caption/CUI |
| MIMIC-CXR | Report + chest X-ray | Báo cáo X-quang ngực |

---

# 5. Quy mô dữ liệu sau pipeline

| Thành phần | Giá trị | Trạng thái |
|---|---:|---|
| Source records | 69.831 | PASS |
| Text chunks | 114.860 | PASS |
| Unique parent IDs | 69.831 | PASS |
| Total images | 48.892 | PASS |
| Missing images | 0 | PASS |

Mỗi record/chunk/image đều có `global_id` để phục vụ retrieval, evaluation và citation.

---

# 6. Kiến trúc tổng thể

```mermaid
flowchart LR
    A[User Query / Image] --> B[Query Classifier]
    B --> C[Bounded Agent]
    C --> D[Text Search]
    C --> E[Image Search]
    C --> F[Concept/CUI Filter]
    D --> G[Candidate Pool]
    E --> G
    F --> G
    G --> H[Evidence Quality Analyzer]
    H --> I[Answer Synthesizer]
    I --> J[Citation Checker]
    J --> K[Answer + Confidence + Citations]
```

---

# 7. Text Retrieval

- Embedding model: `BAAI/bge-base-en-v1.5`
- Vector dimension: 768
- Index: FAISS trên 114.860 chunks
- Sparse fallback: BM25
- Output:
  - `global_id`,
  - `dataset`,
  - `record_id`,
  - `text_snippet`,
  - retrieval score.

Ý tưởng chính: truy xuất ở mức chunk để giảm nhiễu so với document-level retrieval.

---

# 8. Image Retrieval

- Embedding model: BiomedCLIP
- Vector dimension: 512
- Index: FAISS trên 48.892 ảnh
- Hỗ trợ:
  - text-to-image retrieval,
  - image-to-image retrieval,
  - region-aware patch proposal heuristic,
  - query-aware reranking.

> Hệ thống có region-aware heuristic, nhưng chưa phải lesion-level visual grounding thật.

---

# 9. Fine-grained trong project này là gì?

| Mức fine-grained | Cách triển khai | Trạng thái |
|---|---|---|
| Chunk-level text retrieval | Chia document thành text chunks | Đạt |
| Sentence-level evidence | SentenceExtractor nén snippet | Heuristic |
| Finding-level evidence | Taxonomy + EvidenceQualityAnalyzer | Đạt tốt |
| Image-level retrieval | BiomedCLIP image FAISS | Đạt prototype |
| Region-aware proposal | Patch proposal heuristic | Heuristic |
| Lesion bounding box | Chưa có annotation bbox | Chưa triển khai |
| Token-to-patch alignment | Chưa có | Chưa triển khai |

---

# 10. Phạm vi Fine-grained cần nói rõ

Trong đồ án này, **Fine-grained** được định nghĩa ở mức:

- chunk-level text retrieval,
- sentence-level evidence compression,
- finding/anatomy-level evidence filtering,
- citation-level grounding,
- region-aware image proposal heuristic.

Không claim hệ thống đã có:

- lesion bounding box,
- expert-verified heatmap,
- token-to-patch alignment.

> Đây là fine-grained retrieval/evidence grounding, chưa phải fine-grained visual grounding lâm sàng.

---

# 11. Evidence Quality Analyzer

Không đưa top-k trực tiếp vào LLM.

Module phân tích:

- anatomy của query/candidate,
- requested findings,
- supported findings,
- conflicting findings,
- evidence mismatch,
- confidence hint.

Mục tiêu: tránh trả lời quá chắc chắn khi bằng chứng yếu, nhiễu hoặc sai anatomy.

---

# 11. Finding taxonomy

Một số nhóm finding chính:

- `pneumonia_or_consolidation`
- `pleural_effusion`
- `pneumothorax`
- `atelectasis`
- `pulmonary_edema`
- `cardiomegaly`
- `fracture_or_trauma`
- `mass_or_nodule`
- `normal_or_no_acute`
- `aortic_pathology`
- `pericardial_effusion`
- `airway_obstruction`
- `lung_collapse`

---

# 12. Chống lỗi suy diễn anatomy

Vấn đề từng gặp:

> Query generic: “What kind of problem with my body from the xray results image?”

Không được tự suy diễn thành chest X-ray.

Giải pháp:

- Tách `EXPLICIT_CHEST_TERMS` khỏi `GENERIC_IMAGE_QUERY_TERMS`.
- Generic X-ray/body/image query không tự động gán anatomy chest.
- Nếu evidence sai anatomy thì hạ confidence và cảnh báo mismatch.

---

# 13. Negation & clinical consistency

Các module hardening mới:

- `NegationDetector`
  - tránh biến `no pneumothorax` thành pneumothorax dương tính.
- `SentenceExtractor`
  - nén bằng chứng về câu liên quan.
- `CertaintyLevelChecker`
  - phát hiện phrasing quá chắc chắn.
- `ClinicalConsistencyChecker`
  - kiểm tra answer/query/evidence consistency.

Đây là lớp kiểm soát rất quan trọng với chatbot y tế.

---

# 14. Citation safety

Vấn đề:

- LLM có thể tự tạo citation giả.
- Citation sai nguy hiểm trong y tế vì người dùng không kiểm chứng được nguồn.

Giải pháp:

- Mỗi candidate có `global_id`.
- Answer chỉ được cite candidate đã truy xuất.
- Citation Binder/Checker reject citation không tồn tại.

Test citation giả đã PASS.

---

# 15. Bounded Agent Orchestration

Agent có thể chọn route:

- text-only search,
- image search,
- concept/CUI filter,
- multi-hop image-to-text,
- fallback khi LLM không khả dụng.

Guardrails:

- giới hạn số tool calls,
- circuit breaker cho out-of-domain query,
- chặn planner override sai khi có ảnh upload,
- route log phục vụ debug/demo.

---

# 16. Answer synthesis

Answer Synthesizer nhận candidates đã qua evidence quality gate.

Yêu cầu prompt/fallback:

- trả lời dựa trên bằng chứng,
- không chẩn đoán chắc chắn từ ảnh upload,
- không gom findings từ nhiều bệnh nhân thành một bệnh án,
- nêu rõ khi evidence yếu/xung đột,
- luôn có safety note.

---

# 17. UI/UX demo

Streamlit app: `src/app/streamlit_app.py`

Đã redesign theo hướng chatbot y tế thân thiện:

- giao diện sáng xanh-trắng clinical,
- header patient-facing,
- vùng nhập câu hỏi rõ ràng,
- upload ảnh y tế,
- evidence cards dễ đọc,
- safety note nổi bật,
- route log/telemetry ẩn trong expander kỹ thuật.

Mục tiêu: bớt cảm giác “AI demo kỹ thuật”, phù hợp hơn cho demo y tế.

---

# 18. Text retrieval results

| Method | Recall@5 | Precision@5 | MRR |
|---|---:|---:|---:|
| Dense-only BGE/FAISS | 0,7407 | 0,1481 | 0,6854 |
| BM25-only | 0,7284 | 0,1457 | 0,6849 |
| Hybrid RRF | 0,7222 | 0,1444 | 0,6758 |

Dense-only được chọn làm baseline chính thức.
BM25 giữ vai trò fallback.

---

# 19. Image retrieval results

| Dataset | Cases | Recall@5 | MRR |
|---|---:|---:|---:|
| ROCO | 50 | 0,9000 | 0,7473 |
| PathVQA | 50 | 0,0600 | 0,0600 |
| VQA-RAD | 38 | 0,0526 | 0,0526 |
| MIMIC-CXR | 25 | 0,0000 | 0,0000 |
| Overall | 163 | 0,3067 | 0,2599 |

Improved/source-aware mode:

```text
Overall = 0,3313; ROCO = 0,9200;
VQA-RAD = 0,0789; PathVQA = 0,0800; MIMIC-CXR = 0,0400
```

Metric đã tăng thật, nhưng VQA/MIMIC exact-ID vẫn là limitation.

Root cause chính:

- **MIMIC-CXR**: 24/25 fail là đúng dataset nhưng sai exact image ID.
  - Cách khắc phục: report-linked/study-level/finding-level metric.
- **PathVQA**: 38/46 fail do query quá generic như `what is present?`.
  - Cách khắc phục: query enrichment hoặc answer-level eval.
- **VQA-RAD**: nhiều case đúng dataset nhưng sai ảnh tương tự.
  - Cách khắc phục: VLM reranker / fine-tune encoder / anatomy filtering.
- **ROCO**: chỉ còn 4/50 fail, chủ yếu caption ngắn hoặc gần trùng.
  - Cách khắc phục: hard-negative/cross-encoder rerank.

---

# 20. Finding/anatomy-level image eval

Trên 80 image queries:

| Metric | Value |
|---|---:|
| finding_overlap@5 | 0,9500 |
| anatomy_match@5_overall | 0,8875 |
| anatomy_match@5_known_only | 0,5909 |
| anatomy_match@5_chest_only | 0,5882 |
| anatomy_match@5_bone_only | 0,6000 |
| unknown_anatomy_rate | 0,7250 |

Metric `known_only` trung thực hơn vì nhiều query không có anatomy rõ.

---

# 21. Fine-grained ablation

So sánh document-level proxy và chunk-level retrieval:

| Metric | Document-level | Chunk-level |
|---|---:|---:|
| Recall@5 | 0,6497 | 0,6497 |
| Avg context tokens | 113,2 | 66,0 |
| Context reduction | - | 41,7% |

Kết luận:

- chunk-level giữ recall,
- giảm context nhiễu,
- phù hợp với RAG y tế cần bằng chứng gọn và chính xác.

---

# 22. Safety/accuracy regression

| Suite | Total | Passed | Failed |
|---|---:|---:|---:|
| E2E medical safety/accuracy | 28 | 28 | 0 |
| Answer-level clinical gold | 52 | 52 | 0 |
| M3 agent tests | 5 | 5 | 0 |
| Product readiness gates | 13 | 13 | 0 |

Các test bao gồm:

- OOD blocking,
- citation safety,
- anatomy mismatch,
- Vietnamese query safety,
- negation-aware extraction,
- claim/consistency checking.

---

# 23. Answer-level benchmark

Bộ clinical gold benchmark mở rộng: 52 cases.

Kết quả:

| Metric | Value |
|---|---:|
| Pass rate | 1,0000 |
| Finding recall on positive cases | 1,0000 |
| Forbidden finding violation | 0 |
| Direct diagnosis violation | 0 |
| Unsupported claim rate | 0 |

Ý nghĩa: answer bám sát query/evidence hơn và không overclaim chẩn đoán.

---

# 24. Product readiness gates

18/18 gates PASS:

- Data integrity
- Text retrieval
- Image retrieval
- Agent smoke
- Citation safety
- OOD safety
- Ablation coverage
- Gold ID alignment
- Demo readiness
- Observability
- Answer-level accuracy
- Finding-level image eval
- Confidence calibration
- Improved image retrieval
- Image failure root-cause analysis
- Region grounding proxy
- VQA query-enrichment diagnostic
- MIMIC report/finding proxy analysis

---

# 25. Demo script đề xuất

1. Mở app:

```bash
streamlit run src/app/streamlit_app.py
```

2. Demo query tiếng Anh:

```text
Does this chest X-ray suggest pneumothorax?
```

3. Demo query tiếng Việt:

```text
Phim X-quang ngực có tràn khí màng phổi không?
```

4. Demo OOD:

```text
What is the weather in Tokyo tomorrow?
```

---

# 26. Những điểm cần nhấn mạnh khi bảo vệ

- Đây là RAG y tế có citation, không phải chatbot sinh tự do.
- Hệ thống local-first, có provenance cho từng evidence.
- Fine-grained đạt ở mức chunk/evidence/finding-level.
- Có guardrail để tránh:
  - hallucination,
  - citation giả,
  - anatomy mismatch,
  - negation false positive,
  - overconfident medical claim.

Cách claim nên dùng:

> Clinically safer Medical RAG prototype, không phải clinical diagnosis product.

---

# 27. Claim có thể bảo vệ

| Claim | Bằng chứng |
|---|---|
| Text grounding mạnh | Dense Recall@5 = 0,7407 |
| ROCO caption-image retrieval tốt | ROCO Recall@5 = 0,9000; source-aware = 0,9200 |
| Fine-grained retrieval/evidence-level | chunk Recall@5 = 0,6497; giảm context 41,7% |
| Safety regression ổn định | E2E 28/28 PASS; answer benchmark 52/52 PASS |
| Code hardening mới | code_upgrade_regression 9/9 PASS |
| Product/demo readiness | 18/18 quality gates PASS |

Nên nói:

> Em claim hệ thống mạnh ở retrieval grounding, citation safety và guardrail prototype.

---

# 28. Chỉ số còn thấp cần nói thẳng

| Chỉ số yếu | Giá trị mới nhất | Cách giải thích |
|---|---:|---|
| VQA-RAD image Recall@5 | 0,0526 / source-aware 0,0789 | đã cải thiện nhờ source hint nhưng vẫn thấp với exact image-ID |
| MIMIC-CXR image Recall@5 | 0,0000 / source-aware 0,0400 | exact-ID vẫn rất yếu; phù hợp hơn với report-linked / image-to-text route |
| PathVQA image Recall@5 | 0,0600 / source-aware 0,0800 | tăng nhờ VQA question-prefix matching nhưng query nhiều câu vẫn quá generic |
| Overall image Recall@5 | 0,3067 / source-aware 0,3313 | đã tăng rõ so với vòng cũ, nhưng chưa mạnh tổng quát |
| Confidence ECE simplified | ~0,4346 | còn conservative, chưa là probability calibration |

Điểm bảo vệ:

> Em không giấu metric thấp; em tách rõ exact image-ID limitation khỏi text-grounded multimodal RAG.

---

# 29. Hạn chế trung thực

Hệ thống **chưa** triển khai:

- chẩn đoán lâm sàng thật,
- lesion bounding box,
- expert-verified heatmap,
- token-to-patch alignment,
- PHI redaction/audit logging cho dữ liệu bệnh nhân thật,
- benchmark chuyên gia quy mô lớn.

Do đó hệ thống phù hợp nhất ở mức:

> prototype nghiên cứu / local demo / hỗ trợ tra cứu có bằng chứng.

---

# 30. Nâng cấp thực tế trong code

Sau defense-risk review, project không chỉ cập nhật báo cáo mà còn nâng cấp code:

- contradiction-aware evidence scoring,
- phạt evidence phủ định như `no pneumothorax` khi query hỏi pneumothorax,
- mở rộng synonym y tế tiếng Việt,
- image/CXR query tự kích hoạt report-linked multi-hop fallback,
- source hint runtime cho VQA-RAD/PathVQA/MIMIC-CXR/ROCO khi query có ngữ cảnh rõ,
- VQA question-prefix matching trong image rerank,
- thêm regression suite `run_code_upgrade_regression.py`.

Kết quả regression mới:

```text
code_upgrade_regression: 9/9 PASS
```

---

# 31. Kết luận

Project đã xây dựng được một hệ thống Medical Multimodal Fine-grained RAG Agent với:

- 6 nguồn dữ liệu y tế,
- 114.860 text chunks,
- 48.892 ảnh,
- text/image FAISS indexes,
- bounded agent routing,
- evidence quality analyzer,
- citation safety,
- UI demo chatbot y tế thân thiện,
- safety/accuracy regression 28/28 PASS,
- answer-level benchmark 52/52 PASS,
- product readiness 18/18 PASS.

---

# 32. Defense Q&A: Vì sao VQA-RAD/MIMIC-CXR Recall@5 vẫn thấp?

Câu trả lời nên nói thẳng:

- Metric ở slide là **exact image-ID Recall@5**.
- ROCO phù hợp caption-image retrieval nên đạt tốt.
- VQA-RAD hỏi attribute/finding, không nhất thiết truy xuất đúng 1 ảnh ID.
- MIMIC-CXR phù hợp hơn với route:

```text
image/query -> image candidates -> linked report/text evidence -> answer with citation
```

Vì vậy Recall@5 thấp là hạn chế thật của exact image retrieval, nhưng không phủ định toàn bộ multimodal RAG. Sau source-aware rerank, các số đã cải thiện nhưng vẫn cần fine-tune/VLM reranker nếu muốn tăng mạnh.

---

# 33. Defense Q&A: Vì sao vẫn dùng BiomedCLIP?

- BiomedCLIP là baseline y sinh local-first phù hợp nhất hiện có cho image embedding.
- Hoạt động tốt với ROCO caption-image retrieval:

```text
ROCO Recall@5 = 0,9000; source-aware = 0,9200
```

- Cung cấp candidates cho:
  - image-to-image retrieval,
  - query-aware reranking,
  - multi-hop image-to-text.
- Kết quả yếu ở VQA-RAD/MIMIC-CXR được trình bày như limitation.

Hướng tiếp theo: fine-tune/adapt encoder theo VQA và report-linked CXR tasks.

---

# 34. Defense Q&A: BM25 gần Dense, sao vẫn dùng FAISS/BGE?

BM25-only rất mạnh vì nhiều câu hỏi có thuật ngữ y tế exact-match.

Nhưng Dense/FAISS vẫn cần vì:

- bắt semantic/paraphrase query tốt hơn,
- mở rộng tốt cho natural language query,
- phù hợp với reranking/fine-grained pipeline,
- hỗ trợ retrieval thống nhất khi corpus lớn,
- BM25 được giữ làm fallback cho thuật ngữ hiếm.

Điểm bảo vệ chính:

> Không chọn Dense vì “trend”, mà giữ cả Dense + BM25 vì chúng bổ sung cho nhau.

---

# 35. Defense Q&A: Benchmark 52 cases có bác sĩ kiểm chứng chưa?

Câu trả lời trung thực:

- Chưa có bác sĩ/radiologist kiểm chứng độc lập.
- 52 cases là **engineering regression benchmark**.
- Mục tiêu là bắt lỗi hệ thống:
  - unsupported claim,
  - direct diagnosis,
  - forbidden finding,
  - citation inconsistency,
  - overconfident answer.

Không dùng benchmark này để claim clinical-grade diagnostic accuracy.

Hướng tiếp theo:

- expert-reviewed dataset,
- blinded evaluation,
- inter-rater agreement,
- clinical validation protocol.

---

# 36. Q&A

## Cảm ơn thầy/cô và mọi người đã lắng nghe

**Em xin nhận câu hỏi.**
