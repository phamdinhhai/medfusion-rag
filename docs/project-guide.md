# PROJECT_GUIDE — Medical Multimodal Fine-grained RAG Agent

> Đồ án 2 — Chương trình Kỹ sư Generative AI, Đại học Bách khoa Hà Nội
> Vai trò tài liệu: **Project Charter + Technical Design Doc + Execution Runbook** — viết bởi vai trò Project Manager/Tech Lead cho chính người thực thi (1 sinh viên/nhóm nhỏ), dùng để tự lập kế hoạch, tự build, tự đánh giá và tự nghiệm thu (self-graded acceptance).
> Phiên bản: v1.0 — 2026-06-20
> Nguồn dữ liệu căn cứ: `DATASETS_OVERVIEW.md` (audit ngày 2026-06-20, root `d:\Documents\Project\KS_Project_2\data`)

---

## 0. Cách dùng tài liệu này

Tài liệu chia thành 10 phần, đọc theo thứ tự khi onboard, nhưng dùng như **reference** khi build:

| Phần | Nội dung | Dùng khi nào |
|---|---|---|
| 1 | Tóm tắt điều hành & phạm vi | Trước khi bắt đầu, để chốt scope |
| 2 | Phân tích dữ liệu thực tế | Trước khi viết code xử lý data |
| 3 | Kiến trúc tổng quan (system design) | Trước khi code module đầu tiên |
| 4 | Kiến trúc chi tiết theo module | Trong lúc code từng module |
| 5 | Data pipeline chi tiết | Khi build M1 |
| 6 | Retrieval & Indexing chi tiết | Khi build M2 |
| 7 | Agent / Orchestration chi tiết | Khi build M3 |
| 8 | Evaluation framework | Khi build M4, và xuyên suốt |
| 9 | Lộ trình thực thi 12+ tuần | Quản lý tiến độ hàng tuần |
| 10 | Rubric tự nghiệm thu & Definition of Done | Cuối mỗi milestone và cuối project |

Quy ước: mọi đường dẫn dùng `/` (Linux-style) trong code/pipeline dù bạn đang ở Windows (`d:\Documents\...`) — dùng `pathlib.Path` trong Python, không hardcode backslash.

---

## 1. Tóm tắt điều hành & Phạm vi

### 1.1. Đề bài gốc

```
Tên: Medical Multimodal Fine-grained RAG Agent
Mục tiêu: Hệ thống RAG multimodal cho domain y tế, nhận text + image,
thực hiện fine-grained retrieval, sinh câu trả lời có citation.
```

Ba từ khóa bắt buộc phải thể hiện được trong sản phẩm cuối, vì đây cũng chính là 3 tiêu chí hội đồng sẽ hỏi:

1. **Multimodal** — hệ thống phải nhận cả text-only query và text+image query, và phải retrieve được cả text passage và image (không chỉ "đọc OCR ảnh thành text rồi coi như text-only" — đó là multimodal giả).
2. **Fine-grained retrieval** — không chỉ "tìm document liên quan" (coarse), mà phải retrieve ở mức **granular**: đoạn văn cụ thể (không phải cả report), vùng/đặc điểm cụ thể trong ảnh khi có thể (không phải cả ảnh), và phải có cơ chế đo được "fine-grained" này (xem 1.4 và Phần 8).
3. **Citation** — mọi câu trả lời sinh ra phải trace được về nguồn cụ thể (dataset, record_id, span text hoặc vùng ảnh), không phải citation trang trí.

### 1.2. Quyết định khung (đã chốt với người thực hiện)

| Quyết định | Lựa chọn | Lý do |
|---|---|---|
| Timeline | 12+ tuần | Đủ thời gian làm kiến trúc đầy đủ + ablation study, không cần cắt góc |
| `raw_pdfs` (phác đồ BYT tiếng Việt) | **Stretch goal** — Phase mở rộng M6, optional, làm sau khi 5 dataset chính đã chạy ổn | Giữ rủi ro thấp cho lõi đồ án (PDF tiếng Việt scan + OCR + bảng biểu là bài toán riêng, không nên là blocker cho core RAG) |
| Mức độ "Agent" | **Bounded tool-calling agent** (không phải open-loop agent) — chi tiết Phần 3.3 và Phần 7 | Phù hợp 1 sinh viên/nhóm nhỏ: đủ "agentic" để xứng tên đề tài và để bảo vệ trước hội đồng, nhưng có giới hạn số bước/budget rõ ràng để tránh non-determinism khi demo và khi eval |

### 1.3. Trong phạm vi (In-scope) vs Ngoài phạm vi (Out-of-scope)

**In-scope (bắt buộc, M0–M5):**
- Pipeline xử lý 5 dataset chính: `medqa`, `bioasq` (text-only) + `vqa_rad`, `pathvqa` (image+QA) + `roco` (image/caption) + `mimic_cxr` (report+image) — đã processed sẵn, audit sạch (100% ảnh tồn tại, 0 missing).
- Hệ thống index kép: text vector index (dense) + image vector index (dense, CLIP-family hoặc tương đương biomedical) + (tuỳ Phase) sparse/BM25 cho text.
- Fine-grained retrieval: chunk-level cho text (không phải document-level), region/patch-aware cho ảnh khi feasible.
- Agent orchestration: router phân loại query → chọn route retrieval (text-only / image-only / multimodal) → multi-hop nếu cần → re-rank → answer synthesis có citation.
- Citation: mỗi câu trả lời gắn `(dataset, record_id, image_path?, text_span?)`.
- Evaluation: dùng `eval_cases_final.json` (275 case) làm benchmark chính + bộ tự thiết kế bổ sung đo riêng "fine-grained" (xem Phần 8).
- Báo cáo + slide bảo vệ đồ án.

**Out-of-scope (không làm, ghi rõ trong báo cáo để hội đồng không hỏi nhầm là thiếu):**
- Training/fine-tune lại các foundation model (embedding model, VLM, LLM) từ đầu — dùng pretrained + có thể LoRA fine-tune nhẹ nếu Phase 5 còn dư thời gian, không phải bắt buộc.
- Triển khai production (auth, multi-tenant, billing) — đây là đồ án nghiên cứu/kỹ thuật, không phải SaaS.
- Realtime streaming ảnh y tế (DICOM streaming) — chỉ xử lý ảnh tĩnh đã có trong dataset.
- Tự thiết kế lại `raw_pdfs` pipeline thành core — chỉ làm nếu vào M6.

### 1.4. Định nghĩa "Fine-grained" — chốt rõ để tránh mơ hồ khi đo

Đây là điểm dễ bị hội đồng "bắt" nhất nếu không định nghĩa rõ từ đầu. Trong tài liệu này, fine-grained được hiểu và đo theo 2 trục:

- **Trục Text**: retrieval ở granularity **chunk** (~150–400 token, theo cấu trúc câu/đoạn), KHÔNG phải document/record nguyên bản. Với `mimic_cxr`, một record có thể có nhiều câu trong findings — phải chunk theo câu/nhóm câu, không trả nguyên cả findings block khi chỉ 1 câu liên quan.
- **Trục Image**: tối thiểu phải đạt **image-level fine-grained matching** (embedding ảnh riêng biệt theo từng ảnh, không gộp theo dataset hoặc theo bệnh nhân). Nếu thời gian cho phép (Phase 5+), nâng cấp lên **region-level** bằng cách dùng bounding-box/patch embedding (vd. chia ảnh radiology thành grid patches hoặc dùng object/region detector y tế nếu có sẵn pretrained phù hợp) — đây là phần tạo điểm khác biệt (differentiator) cho đồ án so với một RAG multimodal "thường".

Tiêu chí đo cụ thể đặt ở Phần 8.

---

## 2. Phân tích dữ liệu thực tế (dựa trên `DATASETS_OVERVIEW.md`)

### 2.1. Bức tranh tổng thể

| Dataset | Rows | Modal | Vai trò trong hệ thống | Rủi ro chính |
|---|---:|---|---|---|
| `medqa` | 12,723 | text-only | Text RAG backbone — QA lâm sàng dạng MCQ/short-answer | Audit ghi `duplicate_count = 12,723` (do liệt kê trùng raw+canonical) — **không phải lỗi data thật**, chỉ là lỗi audit script. Phải verify lại bằng tay (Phần 5.2) |
| `bioasq` | 8,216 | text-only | Text RAG backbone — biomedical QA có context dài hơn medqa | `text` field có format `<answer> ... <context> ...` — cần parse tách field trước khi chunk, không chunk thô |
| `vqa_rad` | 2,244 | text+image | Multimodal core — ảnh X-quang + QA ngắn (yes/no, single-word) | Answer thường rất ngắn (`yes`) → khó dùng làm "answer" sinh citation đầy đủ, cần dùng làm **eval set cho retrieval accuracy**, không phải nguồn answer synthesis chính |
| `pathvqa` | 3,600 | image+QA | Multimodal core — ảnh bệnh học pathology | Domain pathology khác X-quang (`vqa_rad`) và khác CXR (`mimic_cxr`) → embedding ảnh phải đủ tổng quát cross-domain, hoặc cần test riêng theo domain |
| `roco` | 12,415 | image/caption | Image-caption retrieval — corpus ảnh lớn nhất về số loại ảnh đa dạng (CT, MRI, X-quang...) + có CUI (UMLS concept) trong metadata | CUI là tài sản quý — dùng làm **structured grounding signal**, không nên bỏ qua (xem 2.3) |
| `mimic_cxr` | 30,633 | report+image | Multimodal core lớn nhất — báo cáo X-quang ngực đầy đủ (Findings + Impression) | Dataset lớn nhất → ưu tiên tối ưu indexing (batch embedding) ở đây trước; report text dài hơn caption của roco → chunk theo câu là bắt buộc |

**Tổng dòng dữ liệu chính**: 12,723 + 8,216 + 2,244 + 3,600 + 12,415 + 30,633 = **69,831 record** (5 dataset chính + medqa). Tổng ảnh thực: 2,244 + 3,600 + 12,415 + 30,633 = **48,892 ảnh**.

### 2.2. Schema canonical chung (điểm mạnh cần khai thác)

Tất cả 6 dataset đều share schema:

```
dataset, split, record_id, question, answer, text, image_path, metadata
```

→ Đây là lợi thế lớn: **không cần 6 parser riêng**, chỉ cần 1 `CanonicalRecord` schema (Pydantic) và 6 *adapter* mỏng chuẩn hoá field đặc thù (vd. tách `<answer>/<context>` của bioasq, hoặc map `findings/impression` của mimic_cxr vào `text`). Thiết kế pipeline phải tận dụng điểm này — xem Phần 5.1.

### 2.3. Tín hiệu đặc biệt cần khai thác cho "fine-grained"

- **ROCO có CUI (UMLS Concept Unique Identifier)** trong metadata (ví dụ `C0040405`). Đây là **structured medical concept**, không phải free text. Dùng CUI để:
  - Làm thêm 1 trục retrieval phụ: concept-based filtering trước khi dense retrieval (giảm search space, tăng precision — đúng tinh thần "fine-grained").
  - Làm ground-truth phụ trợ cho eval: nếu câu hỏi liên quan đến 1 concept, kiểm tra ảnh retrieve có đúng CUI không.
- **VQA-RAD / PathVQA** có câu hỏi dạng yes/no hoặc bounded-vocab — phù hợp để đo **retrieval accuracy theo từng loại câu hỏi con** (vị trí, hiện diện, đếm số lượng...) → đây chính là cách đo fine-grained ở trục ảnh khi chưa làm tới region-level.
- **MIMIC-CXR Findings/Impression** có cấu trúc câu rõ (mỗi câu thường mô tả 1 cơ quan/hiện tượng) → chunk theo câu tự nhiên ăn khớp với "fine-grained chunk" định nghĩa ở 1.4.

### 2.4. Vấn đề chất lượng dữ liệu đã biết — và phương án xử lý

| # | Vấn đề (theo audit) | Mức độ | Phương án xử lý |
|---|---|---|---|
| 1 | `medqa` audit báo `duplicate_count = 12,723` | Cần verify, không panic | Bước đầu M1: viết script đếm `record_id` unique trên file canonical → nếu unique count = 12,723 thì xác nhận đây là lỗi audit (đếm cả raw lẫn canonical), pipeline chỉ đọc `*.canonical.jsonl`, bỏ qua raw `*.jsonl` song song |
| 2 | `bioasq.text` format `<answer> ... <context> ...` lẫn trong 1 string | Cần xử lý bắt buộc | Adapter riêng tách bằng regex/string split tại bước canonical hoá, KHÔNG chunk thô chuỗi raw có lẫn answer |
| 3 | `pathvqa` không có dòng "processed splits" liệt kê đầy đủ như khác trong audit tổng | Thấp — đã có summary riêng xác nhận | Dùng trực tiếp `pathvqa_processed.summary.json` làm nguồn xác nhận thay vì audit tổng |
| 4 | `raw_pdfs` excluded khỏi eval hiện tại | Theo quyết định 1.2 — giữ excluded ở core, optional ở M6 | Không xử lý ở Phase 1–4 |
| 5 | `eval_cases_final.json` không có case nào từ `pathvqa` | Eval set hiện tại thiếu coverage 1 dataset multimodal | Phải tự bổ sung thêm eval case cho `pathvqa` ở M4 (xem Phần 8.4) — đừng chỉ dùng nguyên 275 case có sẵn và báo cáo "đã eval đầy đủ" |
| 6 | Tổng image cases trong eval hiện tại = 113/275 (~41%) | Trung bình, nên tăng tỷ trọng multimodal eval vì đây là core selling point | Bổ sung thêm ≥ 50 case multimodal khi build custom eval set M4 |

### 2.5. Dung lượng & ước tính tài nguyên

Processed file sizes (từ overview, mục 5): tổng ~81.8 MB jsonl text-processed (không tính ảnh raw, vốn nằm riêng trong từng `images/` folder). Đây là **dữ liệu nhỏ với tiêu chuẩn vector DB hiện đại** — toàn bộ pipeline có thể chạy trên 1 máy cá nhân có GPU tầm trung (hoặc CPU-only cho indexing, GPU chỉ cần khi serving VLM/embedding lúc inference). Không cần cluster, không cần distributed indexing. Điều này ảnh hưởng trực tiếp đến lựa chọn vector DB ở Phần 4 (ưu tiên local-first: FAISS/Qdrant local, không cần Pinecone/managed service).

---

## 3. Kiến trúc tổng quan (System Design)

### 3.1. Nguyên tắc thiết kế (Design Principles)

1. **Separation of retrieval and reasoning.** Module retrieval (tìm gì) tách biệt hoàn toàn với module reasoning/agent (quyết định tìm thế nào, khi nào dừng). Lý do: cho phép test và đo riêng từng phần — một yêu cầu bắt buộc của eval khoa học (Phần 8), và giúp debug khi demo lỗi (biết lỗi do retrieval kém hay do agent routing sai).
2. **Index theo modality riêng, hợp nhất ở tầng truy vấn.** Không nhồi text-embedding và image-embedding vào cùng 1 vector space nếu không dùng chung 1 model multimodal embedding thật sự đồng nhất (vd CLIP-biomedical). Mặc định: 2 index riêng (`text_index`, `image_index`) + 1 *fusion layer* ở tầng agent quyết định khi nào cần cái nào.
3. **Mọi chunk/record đều có `provenance` bất biến.** Citation không sinh ra ở bước cuối bằng cách "yêu cầu LLM trích nguồn" (dễ hallucinate) — mà retrieval result tự mang theo `(dataset, record_id, split, image_path?, char_span?)` xuyên suốt pipeline, answer synthesis chỉ *gắn lại* cái đã có, không tự bịa.
4. **Bounded agent, không open-loop.** Agent có ngân sách cố định: tối đa N bước tool-call (mặc định N=4), có circuit-breaker dừng khi đã đủ context hoặc khi lặp lại route đã thử. Điều này giúp latency dự đoán được khi demo trực tiếp trước hội đồng và giúp eval có thể reproduce (không bị agent "đi lang thang" khác nhau giữa 2 lần chạy cùng 1 câu hỏi).
5. **Build incremental theo modality trước khi build agent.** Thứ tự bắt buộc: Text RAG chạy ổn → Image RAG chạy ổn → Multimodal fusion → Agent orchestration phủ lên trên cùng. Không build agent trước khi 2 nhánh retrieval đã có baseline đo được — nếu không sẽ không biết lỗi nằm ở đâu khi agent trả sai.

### 3.2. Sơ đồ tổng quan hệ thống

```
                                ┌─────────────────────────────┐
                                │         USER QUERY           │
                                │  (text)  or  (text + image)  │
                                └───────────────┬───────────────┘
                                                │
                                ┌───────────────▼───────────────┐
                                │      QUERY UNDERSTANDING       │
                                │  - Intent classify (M3)        │
                                │  - Modality detect             │
                                │  - Query rewrite (optional)     │
                                └───────────────┬───────────────┘
                                                │
                                ┌───────────────▼───────────────┐
                                │      AGENT ORCHESTRATOR        │
                                │  (bounded ReAct-style loop)    │
                                │  budget = 4 tool-calls max      │
                                └──┬───────┬───────┬───────┬─────┘
                                   │       │       │       │
                  ┌────────────────┘  ┌────┘  ┌────┘  ┌────┘
                  ▼                   ▼       ▼       ▼
         ┌─────────────┐    ┌─────────────┐ ┌────────────┐ ┌──────────────┐
         │ tool:        │    │ tool:        │ │ tool:       │ │ tool:        │
         │ text_search  │    │ image_search │ │ concept_    │ │ rerank       │
         │ (dense+BM25) │    │ (dense CLIP) │ │ filter(CUI) │ │ (cross-enc)  │
         └──────┬───────┘    └──────┬───────┘ └─────┬──────┘ └──────┬───────┘
                │                   │                │               │
                ▼                   ▼                ▼               │
         ┌─────────────┐    ┌─────────────┐  ┌─────────────┐         │
         │ TEXT INDEX   │    │ IMAGE INDEX │  │ CUI/Concept │         │
         │ (chunk-level)│    │(image-level/│  │ lookup table│         │
         │ FAISS/Qdrant │    │ region opt.)│  │ (from roco) │         │
         └─────────────┘    └─────────────┘  └─────────────┘         │
                │                   │                │               │
                └─────────┬─────────┴────────┬───────┘               │
                          ▼                  ▼                       │
                ┌─────────────────────────────────────┐               │
                │     RETRIEVED CANDIDATES POOL        │◄──────────────┘
                │  each item carries provenance        │
                └───────────────────┬───────────────────┘
                                    ▼
                ┌─────────────────────────────────────┐
                │       ANSWER SYNTHESIS (LLM/VLM)      │
                │  - grounded generation                │
                │  - citation binding (not free-text)    │
                └───────────────────┬───────────────────┘
                                    ▼
                ┌─────────────────────────────────────┐
                │   FINAL ANSWER + CITATIONS[]          │
                │   {answer, citations: [{dataset,       │
                │    record_id, image_path?, span?}]}   │
                └─────────────────────────────────────┘
```

### 3.3. Mức độ "Agent" — chốt thiết kế cụ thể

Để trả lời câu hỏi mức agentic phù hợp: **Bounded Tool-Calling Agent theo mô hình ReAct rút gọn**, KHÔNG phải:
- ❌ Không phải pipeline cứng (if-else 1 lần rồi trả lời) → vì đề bài yêu cầu "Agent" rõ ràng, và route cứng không xử lý được câu hỏi đa phần (vd "ảnh này có dấu hiệu gì giống với case nào trong tài liệu BYT?" cần 2 hop: image search → text search theo concept tìm được).
- ❌ Không phải open-ended agent (tự quyết số bước, tự gọi tool tùy ý không giới hạn) → vì khó eval reproducible, khó demo, dễ loop vô hạn hoặc tốn token không kiểm soát.
- ✅ **Bounded ReAct**: agent có state machine với tối đa 4 bước reasoning-action, mỗi bước chọn 1 trong 4 tool cố định (`text_search`, `image_search`, `concept_filter`, `rerank`), có rule dừng rõ ràng (đủ confidence, hoặc hết budget, hoặc đã rerank). Đây vừa đủ để gọi là "Agent" thực chất (có reasoning, có quyết định route động theo nội dung câu hỏi) vừa đủ giới hạn để 1 người làm trong 12 tuần build, test, và bảo vệ được logic từng bước trước hội đồng.

Chi tiết state machine ở Phần 7.

### 3.4. Lựa chọn công nghệ (Tech Stack) — và lý do

| Layer | Lựa chọn | Lý do chọn | Phương án thay thế nếu cần |
|---|---|---|---|
| Ngôn ngữ | Python 3.11+ | Ecosystem ML/RAG chuẩn | — |
| Text embedding | `BAAI/bge-base-en-v1.5` hoặc domain-specific (`emilyalsentzer/Bio_ClinicalBERT`-derived embedding, hoặc `pritamdeka/S-PubMedBert-MS-MARCO`) | Cần domain-adapted vì văn bản y khoa có thuật ngữ chuyên biệt; bge làm baseline tổng quát để so sánh ablation | OpenAI `text-embedding-3-large` qua API nếu cần baseline nhanh, có cost |
| Image embedding | `BiomedCLIP` (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) | Pretrained sẵn trên cặp ảnh-text y khoa (bao gồm radiology) — khớp domain `vqa_rad`, `pathvqa`, `roco`, `mimic_cxr` | CLIP gốc (`openai/clip-vit-base-patch32`) làm baseline so sánh để chứng minh domain-adapt tốt hơn |
| Vector DB | **Qdrant** (local, Docker, chạy trên máy cá nhân — KHÔNG chạy trên Kaggle vì Kaggle không hỗ trợ Docker daemon) | Hỗ trợ named vectors, filter theo metadata (CUI, dataset, split) native, dễ self-host trên máy cá nhân, RAM dùng (~1-2GB cho ~70k point) vẫn ổn trong 16GB RAM khi không đồng thời load model nặng | FAISS (in-process, không cần Docker, dùng được cả trên Kaggle) nếu cần index ngay trong notebook Kaggle mà không export/import qua máy cá nhân |
| Sparse retrieval | BM25 (`rank-bm25`) | Bổ trợ dense retrieval cho thuật ngữ y khoa hiếm/exact-match (vd tên thuốc, mã ICD); pure CPU, chạy tốt cả 2 môi trường | Bỏ qua nếu hết thời gian — dense-only vẫn chạy được, ghi rõ trong báo cáo là limitation |
| Re-ranker | Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` hoặc `BAAI/bge-reranker-base`) | Nhẹ (~100-300MB), chạy ổn cả CPU máy cá nhân lẫn GPU Kaggle | — |
| LLM (answer synthesis) | Claude API hoặc GPT-4o-mini / tương đương qua API — **không train từ đầu** | Không tốn VRAM của RTX 2050 (4GB) hay T4 — để dành VRAM cho embedding/VLM; đồ án về RAG architecture, không phải LLM training | Local LLM (Llama-3-8B-Instruct, cần ≥ 6GB VRAM dạng quantized) chỉ khả thi trên Kaggle T4 (16GB VRAM), KHÔNG khả thi full-precision trên RTX 2050 4GB |
| VLM (nếu cần đọc ảnh trực tiếp) | Claude (vision) qua API, hoặc LLaVA-Med chạy trên Kaggle nếu cần offline | LLaVA-Med (~7B) cần GPU ≥ 12GB VRAM thực tế khi load — chỉ chạy được trên Kaggle T4, không chạy được trên RTX 2050 4GB dù có quantize 4-bit (vẫn sát ngưỡng, rủi ro OOM cao) | — |
| Orchestration framework | Tự viết state machine Python | Nhẹ, không phụ thuộc GPU, chạy local hoàn toàn cho việc dev logic agent | LangGraph nếu cần đẩy nhanh tiến độ |
| API serving | FastAPI | Chuẩn, nhẹ, chạy local cho demo | — |
| Frontend demo | Streamlit hoặc Gradio | Chạy local trên máy cá nhân (không cần GPU để serve demo nếu mọi model nặng đã pre-compute embedding và chỉ inference qua API) | — |
| Experiment tracking | Log JSON theo từng run + script tổng hợp | Đơn giản, không cần thêm service nặng cho máy cá nhân | MLflow nếu muốn UI, nhưng cân nhắc thêm RAM overhead trên máy 16GB |

---

## 3.5. Chiến lược Compute Environment (Máy cá nhân ↔ Kaggle)

### 3.5.1. Thông số 2 môi trường

| Môi trường | CPU/RAM | GPU/VRAM | Giới hạn cần lưu ý |
|---|---|---|---|
| Máy cá nhân | i5-11400H, 16GB RAM | RTX 2050, **4GB VRAM** | VRAM rất hạn chế — BiomedCLIP base (~400M params) load ổn, nhưng batch size phải nhỏ (≤16-32 với ảnh 224x224); không đủ cho VLM 7B+ dù quantize |
| Kaggle | (CPU đi kèm, không phải bottleneck) | **T4, 16GB VRAM** | Free tier ~30 giờ GPU/tuần (Anthropic không xác nhận số chính xác hiện tại của Kaggle — kiểm tra lại quota thực tế trong Settings trước khi lập lịch chi tiết), session tối đa 12 giờ liên tục, mất kết nối internet ngoài whitelist trừ khi cấu hình, không có Docker daemon |

### 3.5.2. Phân bổ task theo môi trường — nguyên tắc chung

**Máy cá nhân (dùng cho phần lớn thời gian dev):**
- Toàn bộ M1 (Data Pipeline) — pure CPU, không cần GPU.
- Viết và debug logic adapter, chunker, dedupe, validator.
- Toàn bộ M3 (Agent state machine, tool wrapper, prompt engineering) — vì đây là logic, không phải compute nặng; LLM gọi qua API không tốn VRAM local.
- Qdrant chạy local qua Docker (vector DB cần chạy thường trực, Kaggle không phù hợp cho việc này vì session có giới hạn giờ và sẽ mất state khi hết session nếu không lưu volume).
- Demo app (M5) — chạy local để dễ test nhanh lặp lại nhiều lần.
- Viết báo cáo, slide.

**Kaggle (dùng cho việc cần GPU mạnh hoặc batch lớn, chạy theo "đợt"):**
- Batch embedding toàn bộ `image_manifest.jsonl` qua BiomedCLIP (~48,892 ảnh) — với RTX 2050 4GB sẽ rất chậm và rủi ro OOM ở ảnh lớn, T4 16GB xử lý nhanh hơn nhiều và an toàn hơn.
- Batch embedding toàn bộ `unified_corpus.jsonl` (text) — nhẹ hơn ảnh, có thể chạy local nếu không quá lớn, nhưng nếu chọn embedding model lớn hơn base (vd domain-specific 768-dim nặng) ưu tiên Kaggle để nhanh.
- So sánh BiomedCLIP vs CLIP gốc (ablation 4) — cần load 2 model cùng lúc để so sánh công bằng trên cùng batch, an toàn hơn trên 16GB VRAM.
- Toàn bộ vòng eval cuối (M4, chạy ~340 case × nhiều ablation config) nếu cần load local re-ranker/embedding lặp lại nhiều lần — chạy theo batch trên Kaggle để tận dụng GPU nhanh, tránh máy cá nhân nóng/chậm trong nhiều giờ liên tục.
- (Nếu làm M6) OCR PDF bằng PaddleOCR — có GPU mode, nhanh hơn nhiều trên T4.
- (Nếu thử) LLaVA-Med hoặc Llama-3-8B local cho ablation "VLM đọc trực tiếp" — chỉ khả thi trên Kaggle.

### 3.5.3. Cơ chế đồng bộ dữ liệu giữa 2 môi trường (quan trọng — tránh mất công)

Vì Kaggle session có giới hạn giờ và không liên tục, cần quy ước rõ luồng dữ liệu đi-về để không phải tính toán lại từ đầu mỗi lần mở session mới:

```
Máy cá nhân                          Kaggle
─────────────                        ──────
unified_corpus.jsonl    ──upload──►  Kaggle Dataset (input)
image_manifest.jsonl    ──upload──►  (kèm ảnh, hoặc trỏ tới Kaggle
                                       Dataset version của vqa_rad/
                                       pathvqa/roco/mimic_cxr nếu
                                       đã có sẵn trên Kaggle Hub)
                                            │
                                            ▼
                                      Chạy batch embedding
                                      (BiomedCLIP / text embedder)
                                            │
                                            ▼
                         ◄──download──  embeddings.npy / .parquet
                                         (vector + global_id, KHÔNG
                                          tái tạo lại ảnh/text gốc,
                                          chỉ xuất vector đã encode)
        │
        ▼
  Qdrant local: upsert vector đã có sẵn + payload provenance
  (KHÔNG cần encode lại — tiết kiệm toàn bộ thời gian GPU)
```

Quy tắc bắt buộc: **mọi lần chạy trên Kaggle phải xuất ra file embedding đã lưu (`.npy`/`.parquet`/`.jsonl` kèm vector), không xuất ra "model đã load" hay state tạm** — vì session Kaggle không persistent, mất là mất, phải tách rõ "kết quả cần giữ" (vector) ra khỏi "quá trình tính toán" (chạy model) ngay từ thiết kế script.

### 3.5.4. Lưu ý kỹ thuật cụ thể khi code cho từng môi trường

- Trên máy cá nhân (RTX 2050 4GB): luôn set `batch_size` nhỏ khi thử nghiệm BiomedCLIP local (vd 8-16), dùng `torch.cuda.empty_cache()` giữa các batch lớn, và **luôn có fallback CPU** (`device = "cuda" if torch.cuda.is_available() else "cpu"`) để code chạy được khi không có GPU rảnh (vd khi đang chạy thứ khác).
- Trên Kaggle: bật GPU T4 trong Notebook settings TRƯỚC khi chạy (không tự động), kiểm tra quota còn lại trước khi bắt đầu 1 batch lớn để tránh hết quota giữa chừng làm mất tiến độ batch (lưu checkpoint sau mỗi N record để resume được, không chạy 1 script nguyên khối 48,892 ảnh không có checkpoint).
- Đặt 1 file `config.py` chung với flag `ENV = "local" | "kaggle"` để cùng 1 codebase chạy được cả 2 nơi, chỉ khác đường dẫn input/output và batch_size — tránh viết 2 bộ script riêng cho 2 môi trường (sẽ khó maintain và dễ lệch logic).

---

## 4. Kiến trúc chi tiết theo module (Module Breakdown)

Hệ thống chia 6 module chính (M1–M6), M6 là stretch goal. Mỗi module có input/output rõ, để có thể build và test độc lập (đúng nguyên tắc 3.1.5).

### Sơ đồ phụ thuộc module

```
M0 Setup & repo scaffold
  │
  ▼
M1 Data Pipeline (canonical + chunk + dedupe)
  │
  ├──────────────┐
  ▼              ▼
M2a Text Index   M2b Image Index
  │              │
  └──────┬───────┘
         ▼
M3 Agent Orchestration (router + tool-calling loop)
         │
         ▼
M4 Evaluation Framework
         │
         ▼
M5 Demo App + Báo cáo + Slide bảo vệ
         │
         ▼ (optional, nếu còn thời gian)
M6 raw_pdfs extension (Vietnamese PDF ingestion)
```

### 4.1. M1 — Data Pipeline

**Input**: 6 dataset folder gốc + `data/processed/*.jsonl` đã có sẵn.
**Output**: 1 file `unified_corpus.jsonl` (text chunks, fine-grained) + 1 file `image_manifest.jsonl` (mọi ảnh + metadata + concept nếu có) + báo cáo validate.

Thành phần:
- `CanonicalRecord` schema (Pydantic) thống nhất.
- 6 Adapter (1/dataset) chuẩn hoá field đặc thù → `CanonicalRecord`.
- `Chunker` — chia `text` field thành chunk theo câu/cụm câu (xem Phần 5.3), gắn `chunk_id`, `parent_record_id`, `char_start`, `char_end`.
- `Deduper` — xác minh và loại trùng (xử lý vấn đề `medqa` ở 2.4.1).
- `Validator` — kiểm tra mọi `image_path` tồn tại trên đĩa, mọi `record_id` unique sau dedup, log report.

### 4.2. M2a — Text Index

**Input**: `unified_corpus.jsonl` (chunk-level).
**Output**: Qdrant collection `text_chunks` (dense vectors) + BM25 index (sparse, file pickle hoặc Elasticsearch nhẹ).

Thành phần:
- `TextEmbedder` (wrap model đã chọn ở 3.4, batch encode).
- `TextIndexer` — upsert vào Qdrant với payload đầy đủ provenance.
- `HybridTextRetriever` — tool function: nhận query, trả top-k theo dense, top-k theo sparse, merge (RRF — Reciprocal Rank Fusion) trước khi đưa qua reranker.

### 4.3. M2b — Image Index

**Input**: `image_manifest.jsonl` + ảnh thật trên đĩa.
**Output**: Qdrant collection `images` (dense vectors từ BiomedCLIP) + (Phase mở rộng) `image_regions` collection nếu làm region-level.

Thành phần:
- `ImageEmbedder` (BiomedCLIP image encoder).
- `ImageIndexer` — upsert với payload `{dataset, record_id, image_path, cui?, caption/question_context}`.
- `ImageRetriever` — tool function: nhận **text query** hoặc **ảnh query** (text-to-image hoặc image-to-image), trả top-k.
- (Mở rộng) `RegionProposer` — chia ảnh radiology thành grid 3x3 hoặc dùng simple saliency/edge-based crop, encode riêng từng region để tăng fine-grained.

### 4.4. M3 — Agent Orchestration

Chi tiết đầy đủ ở Phần 7. Tóm tắt thành phần:
- `QueryClassifier` — phân loại query thuộc loại nào (text-only / image-only / multimodal / out-of-domain).
- `AgentLoop` — state machine bounded ReAct.
- 4 Tool wrapper: `text_search`, `image_search`, `concept_filter`, `rerank`.
- `AnswerSynthesizer` — gọi LLM với context đã retrieve + rerank, ép format JSON có citation field bắt buộc.
- `CitationBinder` — validate mọi citation trả về thực sự khớp với candidate đã retrieve (chống hallucinate nguồn).

### 4.5. M4 — Evaluation Framework

Chi tiết đầy đủ ở Phần 8. Tóm tắt thành phần:
- `RetrievalEvaluator` — Recall@k, Precision@k, MRR cho cả text và image riêng.
- `FineGrainedEvaluator` — đo riêng độ chính xác ở mức chunk/region (không phải document).
- `AnswerEvaluator` — so khớp answer (cho case có ground-truth ngắn như vqa_rad) + LLM-as-judge cho case answer dài (bioasq, mimic_cxr).
- `CitationEvaluator` — % câu trả lời có citation hợp lệ (trace được, đúng nguồn).
- `AblationRunner` — script chạy nhiều config (có/không rerank, có/không CUI filter, dense-only/hybrid...) và xuất bảng so sánh.

### 4.6. M5 — Demo App + Báo cáo

- App Streamlit/Gradio: input text + optional upload ảnh → hiển thị answer + citation + ảnh/đoạn text được trích.
- Báo cáo theo cấu trúc chuẩn đồ án BK (đặt ở Phần 9.6).
- Slide bảo vệ — tập trung vào: kiến trúc, fine-grained là gì và đo thế nào, ablation kết quả, demo trực tiếp.

### 4.7. M6 — `raw_pdfs` Extension (Stretch goal, optional)

Chỉ làm nếu M1–M5 đã xong và đạt DoD (Phần 10). Phạm vi:
- PDF text extraction (PyMuPDF/`pdfplumber`) cho PDF có text layer thật.
- OCR fallback (Tesseract `vie` hoặc PaddleOCR) cho PDF scan ảnh — **ước tính cần kiểm tra trước**: lấy mẫu 3–5 PDF, thử extract text layer trước, chỉ OCR nếu thật sự cần (tránh tốn thời gian OCR oan nếu PDF đã có text layer sẵn).
- Chunk theo cấu trúc văn bản hành chính Việt Nam (theo Điều/Khoản/Mục — không chunk theo câu như dataset khác, vì cấu trúc văn bản pháp quy khác văn bản y khoa quốc tế).
- Thêm vào `text_index` như 1 `source_type` riêng, có thể filter riêng khi cần (vì đây là tiếng Việt, embedding model phải multilingual hoặc cần embedding riêng — kiểm tra `BAAI/bge-m3` cho multilingual).

---

## 5. Data Pipeline chi tiết (M1)

### 5.1. Canonical Schema

```python
from pydantic import BaseModel
from typing import Optional, Literal

class CanonicalRecord(BaseModel):
    dataset: Literal["medqa", "bioasq", "vqa_rad", "pathvqa", "roco", "mimic_cxr"]
    split: str                      # train/test/validation/main...
    record_id: str                  # unique trong phạm vi dataset, KHÔNG global unique
    global_id: str                  # = f"{dataset}:{split}:{record_id}" — dùng để dedupe & citation
    question: Optional[str] = None
    answer: Optional[str] = None
    text: str                       # nội dung chính dùng để chunk/embed
    image_path: Optional[str] = None
    modality: Literal["text_only", "image_qa", "image_caption", "report_image"]
    metadata: dict = {}             # giữ nguyên metadata gốc, KHÔNG drop field (CUI nằm ở đây)
```

`global_id` là điểm mấu chốt — toàn bộ pipeline (chunk, index, citation) dùng `global_id` làm khóa chính, không dùng `record_id` trần (vì `record_id` chỉ unique trong 1 dataset, trùng giữa các dataset là khả thi).

### 5.2. Xử lý vấn đề `medqa` duplicate (2.4.1)

```python
# Bước verify TRƯỚC khi viết adapter — chạy 1 lần, ghi log:
import json

def count_unique_record_ids(path):
    ids = set()
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            ids.add(rec["record_id"])
    return len(ids)

# Chỉ đọc *.canonical.jsonl, KHÔNG đọc *.jsonl song song
for split in ["train", "validation", "test"]:
    n = count_unique_record_ids(f"data/medqa/medqa_{split}.canonical.jsonl")
    print(split, n)
# Kỳ vọng: train=10178, validation=1272, test=1273 (khớp audit) → xác nhận
# audit "duplicate_count=12723" là do đếm cả raw lẫn canonical, KHÔNG phải lỗi data thật.
```

Ghi kết quả verify này vào báo cáo (mục data quality) — đây là 1 điểm cộng nhỏ cho thấy đã kiểm tra kỹ thay vì tin mù audit.

### 5.3. Chiến lược Chunking (cốt lõi của "fine-grained")

| Dataset | Chiến lược chunk | Lý do |
|---|---|---|
| `medqa` | Không chunk thêm — mỗi record đã là 1 đơn vị hỏi-đáp ngắn, coi `question + answer (+ giải thích nếu có trong metadata)` là 1 chunk | Câu hỏi MCQ ngắn, chunk nhỏ hơn không có ý nghĩa |
| `bioasq` | Tách `<answer>`/`<context>` trước, sau đó chunk riêng phần `context` theo câu (dùng `nltk.sent_tokenize` hoặc `spaCy` sentence splitter), nhóm 2–3 câu/chunk nếu câu quá ngắn | Context biomedical có thể dài, cần fine-grained ở mức câu/nhóm câu, không trả cả context khi chỉ 1 câu liên quan |
| `vqa_rad` / `pathvqa` | Không chunk text (question ngắn) — chunk-level ở đây là **image-level**, mỗi ảnh = 1 đơn vị retrieval | QA ngắn, granularity nằm ở ảnh không ở text |
| `roco` | Caption thường ngắn (1 câu) — giữ nguyên làm 1 chunk gắn với ảnh, **nhưng tách riêng CUI ra field filter** | Giữ tính atomic của caption-image pair |
| `mimic_cxr` | Tách `findings` và `impression` (nếu schema processed gộp chung trong `text`, cần parse lại theo marker `FINDINGS:`/`IMPRESSION:` nếu còn giữ trong processed; nếu đã gộp phẳng, áp dụng sentence-split như bioasq) → chunk theo câu, mỗi chunk giữ link tới ảnh gốc | Đây là dataset quan trọng nhất để chứng minh fine-grained: 1 ảnh CXR có thể có 5-6 câu Findings, mỗi câu nói về 1 cơ quan khác nhau — fine-grained nghĩa là retrieve đúng câu nói về "tim" khi hỏi về tim, không trả cả block |

**Bước đầu tiên của M1 trước khi viết chunker**: lấy mẫu thật 5–10 record của `mimic_cxr_processed.jsonl` và in ra để xác nhận format thật của field `text` (overview chỉ cho ví dụ tóm tắt, không cho thấy ký tự markers thật) — đừng giả định format rồi code sai.

```python
import json
with open("data/processed/mimic_cxr_processed.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 5: break
        rec = json.loads(line)
        print(repr(rec["text"][:500]))
        print("---")
```

### 5.4. Pipeline thực thi (thứ tự lệnh)

```
1. validate_raw.py        → kiểm tra mọi processed file đọc được, đúng số dòng theo audit
2. inspect_samples.py     → in mẫu thật từng dataset (bước 5.3 trên) — LÀM TRƯỚC KHI VIẾT ADAPTER
3. adapters/*.py          → 6 adapter, mỗi adapter: raw/processed → List[CanonicalRecord]
4. chunk.py                → CanonicalRecord → List[Chunk] (chunk có thêm chunk_id, char_span)
5. dedupe.py                → loại trùng theo global_id, log số lượng loại
6. build_image_manifest.py → tổng hợp toàn bộ image_path + metadata (kể cả CUI) thành 1 file
7. validate_output.py      → đếm lại, so khớp với kỳ vọng ở 2.1 (69,831 record gốc, 48,892 ảnh)
```

Mỗi script ghi log ra `logs/m1_<script_name>.log` và 1 dòng summary JSON ra `reports/m1_summary.json` — dùng làm bằng chứng nghiệm thu M1 (Phần 10).

---

## 6. Retrieval & Indexing chi tiết (M2a/M2b)

### 6.1. Qdrant Collection Design

```python
# Collection: text_chunks
{
  "vectors": {"dense": {"size": 768, "distance": "Cosine"}},  # tùy model chọn ở 3.4
  "payload_schema": {
    "global_id": "keyword",
    "dataset": "keyword",
    "split": "keyword",
    "chunk_id": "keyword",
    "parent_record_id": "keyword",
    "text": "text",
    "char_start": "integer",
    "char_end": "integer",
    "cui": "keyword[]"          # nếu có (mở rộng từ roco sang chỗ khác nếu tìm thấy)
  }
}

# Collection: images
{
  "vectors": {"dense": {"size": 512, "distance": "Cosine"}},  # tùy output dim BiomedCLIP
  "payload_schema": {
    "global_id": "keyword",
    "dataset": "keyword",
    "split": "keyword",
    "image_path": "keyword",
    "caption_or_qa_text": "text",
    "cui": "keyword[]",
    "linked_text_global_id": "keyword"   # với mimic_cxr: ảnh link tới chunk findings tương ứng
  }
}
```

`linked_text_global_id` là điểm quan trọng để làm **multimodal fusion thật** (không phải ghép 2 kết quả riêng lẻ hời hợt): khi agent tìm được 1 ảnh liên quan ở `mimic_cxr`, có thể nhảy thẳng sang đúng chunk text mô tả ảnh đó mà không cần re-search — đây chính là 1 dạng "fine-grained" cross-modal linking, là điểm nhấn kỹ thuật tốt để trình bày trước hội đồng.

### 6.2. Hybrid Text Retrieval — công thức Fusion

```
score_final(chunk) = RRF(rank_dense(chunk), rank_sparse(chunk))

RRF(r1, r2) = 1/(k + r1) + 1/(k + r2)     # k=60 theo convention chuẩn
```

Sau RRF lấy top-20 → đưa qua cross-encoder reranker → lấy top-5 cuối cùng đưa cho agent.

### 6.3. Image Retrieval — 2 chế độ

1. **Text-to-Image** (query là text, tìm ảnh): encode text bằng BiomedCLIP text-tower, search trong collection `images`.
2. **Image-to-Image / Image-to-Text** (query có ảnh upload): encode ảnh bằng BiomedCLIP image-tower, search cả `images` (tìm ảnh tương tự) và `text_chunks` nếu dùng zero-shot cross-modal (BiomedCLIP cùng space cho cả 2 tower nên search image-vector vào text collection vẫn hợp lệ về mặt kỹ thuật, miễn 2 collection cùng embedding model/cùng dim).

### 6.4. Concept Filter (CUI) — tận dụng tín hiệu đặc biệt từ ROCO

```python
def concept_filter(query_text: str, candidate_cuis: set[str]) -> list[str]:
    """
    Trích CUI có thể liên quan từ query (dùng QuickUMLS hoặc scispaCy NER y khoa
    để nhận diện entity trong câu hỏi, map sang CUI nếu có trong vocabulary đã thấy).
    Trả về list CUI để dùng làm payload filter trong Qdrant trước bước dense search,
    giảm search space → tăng precision → đúng tinh thần fine-grained retrieval.
    """
```

Đây là tool thứ 3 trong agent (Phần 7) — không phải bắt buộc chạy mọi query, chỉ chạy khi `QueryClassifier` phát hiện câu hỏi có nhắc tên bệnh/cơ quan cụ thể có khả năng map được CUI.

### 6.5. Baseline cần build TRƯỚC khi build agent (bắt buộc, không bỏ qua)

Theo nguyên tắc 3.1.5 — đo baseline riêng từng nhánh trước khi ghép agent:

| Baseline | Cách đo | Mục tiêu tối thiểu (để tự tin chuyển sang M3) |
|---|---|---|
| Text dense-only | Recall@5 trên eval case text (medqa+bioasq subset) | > 0.5 (nếu thấp hơn, thử model embedding khác trước khi đi tiếp) |
| Text hybrid (dense+sparse+rerank) | Recall@5, so với dense-only | Phải cải thiện rõ so với dense-only, nếu không cải thiện → bỏ sparse, ghi rõ lý do trong báo cáo (không phải mọi kỹ thuật phức tạp đều cần giữ nếu không có tác dụng — đây là điểm cộng về tư duy khoa học, không phải điểm trừ) |
| Image retrieval (BiomedCLIP) | Recall@5 trên eval case image (vqa_rad+pathvqa+roco subset) | > 0.4 (ảnh y khoa khó hơn text nhiều, threshold thấp hơn là hợp lý, miễn ghi rõ so sánh với CLIP gốc) |
| Image retrieval (BiomedCLIP vs CLIP gốc) | So sánh Recall@5 2 model | BiomedCLIP phải tốt hơn CLIP gốc — đây là 1 ablation bắt buộc phải có trong báo cáo, chứng minh domain-adapted embedding có giá trị |

---

## 7. Agent / Orchestration chi tiết (M3)

### 7.1. State Machine (Bounded ReAct)

```
STATE: INIT
  → QueryClassifier xác định: modality_hint ∈ {text, image, both}
                              intent ∈ {factual_qa, image_finding, comparison, out_of_domain}
  → nếu intent == out_of_domain: trả lời "không thuộc phạm vi dữ liệu y tế đã index", DỪNG (không tốn tool-call)

STATE: PLAN (bước 1, luôn chạy)
  Nếu modality_hint == text  → action = text_search(query)
  Nếu modality_hint == image → action = image_search(image_or_query)
  Nếu modality_hint == both  → action = image_search(image) trước (ảnh là evidence chính),
                                 sau đó dùng kết quả ảnh (caption/CUI) làm input cho text_search hop tiếp

STATE: OBSERVE (sau mỗi tool call)
  - Nếu candidates rỗng hoặc score thấp dưới threshold τ: thử route khác (vd nếu text_search
    không ra gì liên quan, thử concept_filter rồi text_search lại) — tối đa 1 lần retry/route
  - Nếu đã có ≥3 candidate với score > τ: chuyển sang RERANK

STATE: RERANK (bắt buộc trước synthesis, không tính vào budget 4 bước — coi là bước cố định)
  → rerank(query, candidates) → top-5

STATE: SYNTHESIZE
  → AnswerSynthesizer(query, top-5 candidates with provenance) → answer + citations[]
  → CitationBinder validate: mọi citation trong answer phải xuất hiện trong top-5 đưa vào prompt
    (nếu LLM tự thêm citation không có trong context → reject, retry synthesis 1 lần,
    nếu vẫn sai → trả answer kèm cảnh báo "citation chưa xác minh được")

STATE: STOP
  Điều kiện dừng (bất kỳ điều kiện nào trước):
  (a) Đã RERANK + SYNTHESIZE xong
  (b) Đã dùng hết 4 bước tool-call mà chưa đủ candidate tốt → trả lời kèm disclaimer "độ tin cậy thấp"
  (c) Phát hiện lặp route giống bước trước (chống loop) → ép sang RERANK với candidate hiện có
```

Budget = 4 tool-call (không tính RERANK/SYNTHESIZE là tool-call, coi là bước pipeline cố định) là số đủ để xử lý case 2-hop (ảnh→concept→text→rerank) mà vẫn có giới hạn cứng, dễ giải trình "tại sao chọn 4" trước hội đồng: case multimodal phức tạp nhất trong dataset (mimic_cxr/roco có CUI) cần tối đa 3 hop thực (image_search → concept_filter → text_search), bước 4 dự phòng cho 1 lần retry.

### 7.2. Tool Interface (contract rõ ràng — để test độc lập từng tool)

```python
class ToolResult(BaseModel):
    tool_name: str
    candidates: list[CandidateItem]   # mỗi item có global_id, score, snippet/image_path
    latency_ms: float

class CandidateItem(BaseModel):
    global_id: str
    dataset: str
    score: float
    text_snippet: Optional[str] = None
    image_path: Optional[str] = None
    cui: Optional[list[str]] = None
```

Mọi tool trả về đúng `ToolResult` — agent loop không cần biết chi tiết bên trong từng tool, chỉ cần contract này. Điều này cho phép unit test từng tool độc lập (mock candidates) trước khi test cả agent loop integration.

### 7.3. Prompt cho AnswerSynthesizer (ép format, chống hallucinate citation)

Nguyên tắc prompt (không phải nguyên văn prompt — viết prompt thật khi code, đây là khung):
- Đưa context dưới dạng list đã đánh số `[1]`, `[2]`... mỗi số gắn 1 `global_id` cụ thể.
- Yêu cầu output JSON: `{"answer": str, "citations": [{"ref": int, "global_id": str}]}`.
- Câu lệnh rõ: "Chỉ dùng thông tin trong context được cung cấp. Nếu context không đủ để trả lời, nói rõ 'không tìm thấy thông tin phù hợp trong dữ liệu đã index', KHÔNG suy luận thêm kiến thức ngoài context."
- `CitationBinder` validate bằng code (không tin LLM tự giác): match `ref` trong citations với index đã đưa vào prompt, match `global_id` có đúng tồn tại trong tập đã retrieve.

### 7.4. Vì sao thiết kế này "đủ Agent" để bảo vệ trước hội đồng

Khi bị hỏi "đây có thực sự là Agent không hay chỉ là pipeline?", câu trả lời chuẩn bị sẵn:
- Có **state phụ thuộc nội dung query** (không phải lệnh cố định cho mọi query) — `QueryClassifier` quyết định route ban đầu, `OBSERVE` quyết định có cần hop tiếp hay không dựa trên *kết quả thực tế* của tool trước, không phải lập trình tuần tự tĩnh.
- Có **multi-hop reasoning thật**: ví dụ output ảnh (CUI) trở thành input cho bước tiếp theo (text_search) — đây là tool-use có phụ thuộc nhân-quả giữa các bước, đặc trưng cốt lõi của agent so với pipeline cứng.
- Có **giới hạn ngân sách tường minh** (bounded) — đây là thiết kế *chủ động*, không phải thiếu sót: agent production thật (kể cả các agent thương mại) đều cần bounded budget để tránh runaway cost/latency; việc giới hạn này là 1 quyết định kỹ thuật có lý do, nên trình bày là điểm mạnh chứ không phải hạn chế.

---

## 8. Evaluation Framework chi tiết (M4)

### 8.1. Nguồn eval — dùng cả 2 lớp, không chỉ lớp có sẵn

**Lớp 1 — Eval có sẵn**: `eval_cases_final.json` (275 case: medqa 50, bioasq 50, vqa_rad 75, roco 50, mimic_cxr 50). Dùng làm benchmark chính cho Recall/Precision/MRR tổng thể, vì đã được thiết kế balance text/image từ trước.

**Lớp 2 — Eval tự bổ sung (bắt buộc, không phải optional)** — vì Lớp 1 có 2 lỗ hổng đã xác định ở 2.4 mục 5 và 6:
- Bổ sung ≥ 30 case cho `pathvqa` (dataset duy nhất KHÔNG có mặt trong eval_cases_final).
- Bổ sung ≥ 20 case **multi-hop thật** (câu hỏi cần cả ảnh + concept + text mới trả lời đúng — ví dụ: "Ảnh X-quang này cho thấy dấu hiệu gì, và theo tài liệu, dấu hiệu đó thường gặp ở bệnh gì?") — đây là case duy nhất thực sự kiểm tra được khả năng *Agent* (Lớp 1 đa số là single-hop).
- Bổ sung ≥ 15 case **fine-grained adversarial**: câu hỏi mà nếu chỉ trả document-level/image-level thô (không fine-grained) sẽ trả sai hoặc trả về nhiễu — ví dụ với mimic_cxr: hỏi cụ thể về 1 cơ quan khi findings có 5 cơ quan khác nhau được đề cập, kiểm tra hệ thống có cô lập đúng câu nói về cơ quan đó hay trả cả block.

### 8.2. Bộ chỉ số (Metrics)

| Nhóm | Metric | Công thức / cách đo | Áp dụng cho |
|---|---|---|---|
| Retrieval (text) | Recall@k, Precision@k, MRR | Chuẩn IR — ground truth = `global_id` của chunk đúng | medqa, bioasq, phần text của mimic_cxr |
| Retrieval (image) | Recall@k, Precision@k | Ground truth = `global_id` ảnh đúng | vqa_rad, pathvqa, roco, mimic_cxr |
| **Fine-grained text** | Chunk-level Recall@k vs **Document-level Recall@k** (so sánh 2 granularity trên cùng query) | Chạy retrieval ở granularity document (gộp lại) và granularity chunk, so kết quả | Toàn bộ text — đây là bằng chứng định lượng cho "fine-grained tốt hơn coarse" |
| **Fine-grained image** | Recall@k của hệ thống region-aware (nếu làm) vs image-level thường | Tương tự trên, ở trục ảnh | Chỉ áp dụng nếu làm region-level (Phase mở rộng) |
| Answer quality (short-answer) | Exact Match / F1 token-level | So `answer` sinh ra với ground-truth (vqa_rad yes/no, medqa MCQ) | medqa, vqa_rad |
| Answer quality (long-answer) | LLM-as-judge (rubric: correctness, completeness, groundedness) — thang 1-5 | Dùng 1 LLM khác (hoặc cùng LLM nhưng prompt riêng, độc lập) để judge, **không tự judge bằng chính model vừa sinh câu trả lời** | bioasq, mimic_cxr |
| Citation | % answer có ≥1 citation hợp lệ; % citation trace đúng nguồn (qua CitationBinder, đo tự động bằng code, không cần LLM judge) | Đếm tự động | Toàn bộ |
| Agent efficiency | Số tool-call trung bình/query, latency trung bình, % case chạm budget tối đa (4 bước) | Log từ AgentLoop | Toàn bộ, đặc biệt case multi-hop |

### 8.3. Ablation Study (bắt buộc có trong báo cáo — đây là phần "khoa học" của đồ án)

| # | Ablation | So sánh | Giả thuyết cần kiểm chứng |
|---|---|---|---|
| 1 | Dense-only vs Hybrid (dense+sparse) | Recall@5 text | Hybrid tốt hơn nhờ exact-match thuật ngữ y khoa |
| 2 | Với/không rerank (cross-encoder) | Recall@5 → Precision@5 sau rerank | Rerank cải thiện precision đáng kể trên top-k nhỏ |
| 3 | Document-level vs Chunk-level retrieval | Recall@5, và đặc biệt là độ "sạch" của context đưa vào LLM (token lãng phí) | Chunk-level fine-grained giảm noise context, tăng groundedness của answer |
| 4 | BiomedCLIP vs CLIP gốc | Recall@5 image | Domain-adapted embedding tốt hơn cho ảnh y khoa |
| 5 | Có/không concept_filter (CUI) | Recall@5 trên subset case có concept rõ (roco-derived) | CUI filter tăng precision khi câu hỏi có nhắc concept cụ thể |
| 6 | Single-hop forced vs Bounded multi-hop agent | Answer quality trên 20 case multi-hop tự tạo (8.1) | Agent multi-hop xử lý case phức tạp tốt hơn pipeline ép single-hop — đây là ablation chứng minh giá trị của phần "Agent" |

Mỗi ablation chạy trên **cùng 1 eval set cố định** (để so sánh công bằng), kết quả xuất ra 1 bảng trong báo cáo + biểu đồ nếu cần.

### 8.4. Kế hoạch bổ sung eval case cho pathvqa và multi-hop (chi tiết thực thi)

```
1. Lấy mẫu ngẫu nhiên 30-40 record từ pathvqa_processed.jsonl (stratified theo split)
2. Với mỗi record: question + answer + image_path đã có sẵn → convert thành eval case
   format giống eval_cases_final.json (giữ đồng nhất schema để dùng chung evaluator)
3. Multi-hop case: chọn 20 record từ roco (có CUI) → tự viết câu hỏi tổng hợp cần
   cả ảnh + concept + text mimic_cxr/bioasq liên quan → ghi ground-truth route kỳ vọng
   (vd: phải đi qua image_search → concept_filter → text_search) để vừa đo answer
   quality vừa đo agent route correctness
4. Fine-grained adversarial: chọn 15-20 record mimic_cxr có Findings nhiều câu (≥4 câu,
   mỗi câu khác cơ quan) → viết câu hỏi chỉ về 1 cơ quan cụ thể → ground truth =
   đúng câu đó, KHÔNG phải cả block findings
5. Output: eval_cases_custom.json, merge logic (không đè) với eval_cases_final.json
   thành eval_cases_v2_full.json dùng cho toàn bộ M4
```

---

## 9. Lộ trình thực thi (12+ tuần)

Nguyên tắc lập lịch: mỗi tuần kết thúc bằng 1 artifact cụ thể kiểm tra được (file, số liệu, hoặc demo chạy được) — không có tuần nào chỉ "đọc/research" mà không sinh ra gì đo được, để tránh trôi tiến độ.

### Tuần 1–2 — M0 + M1 (Setup & Data Pipeline)

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 1 | Setup repo, env, Docker Qdrant. Inspect mẫu thật 6 dataset (5.3). Verify vấn đề medqa duplicate (5.2). Viết `CanonicalRecord` schema + 2 adapter đầu (medqa, bioasq) | Máy cá nhân (pure CPU) | `schema.py`, 2 adapter, log verify medqa |
| 2 | Viết 4 adapter còn lại (vqa_rad, pathvqa, roco, mimic_cxr). Viết Chunker (5.3) + Deduper + Validator. Chạy full pipeline | Máy cá nhân (pure CPU) | `unified_corpus.jsonl`, `image_manifest.jsonl`, `reports/m1_summary.json` đối chiếu đúng số liệu 2.1 |

### Tuần 3–5 — M2a + M2b (Indexing)

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 3 | Setup Qdrant collections (6.1) trên máy cá nhân. Build TextEmbedder, TextIndexer — encode thử nhỏ local trước (vài trăm chunk) để xác nhận code đúng, sau đó nếu chunk text lớn (~70k) chậm trên CPU thì đẩy batch encode lên Kaggle, copy vector `.npy` về | Máy cá nhân (Qdrant + code) + Kaggle (batch encode nếu cần) | Collection `text_chunks` đầy đủ, script `text_search()` chạy thử được vài query tay |
| 4 | Build ImageEmbedder (BiomedCLIP). Test load model + encode thử ~50 ảnh trên RTX 2050 (batch nhỏ 8-16) để xác nhận code đúng và đo VRAM thực tế; sau đó chạy full batch ~48,892 ảnh trên Kaggle T4 (có checkpoint resume, theo 3.5.4), tải `embeddings.npy` về để upsert Qdrant local. So sánh BiomedCLIP vs CLIP gốc trên Kaggle (load 2 model cùng lúc cần VRAM lớn) | Máy cá nhân (code+test nhỏ) → Kaggle (full batch + ablation 2 model) → Máy cá nhân (upsert Qdrant) | Collection `images` đầy đủ, bảng so sánh sơ bộ 2 model, file checkpoint log |
| 5 | Build HybridTextRetriever (RRF) + reranker (nhẹ, chạy CPU ổn). Đo baseline bắt buộc (6.5) cho cả text và image | Máy cá nhân | `reports/m2_baseline.json` với đầy đủ số Recall@5/Precision@5 theo 6.5 |

### Tuần 6–8 — M3 (Agent Orchestration)

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 6 | Build QueryClassifier (rule-based hoặc few-shot LLM qua API). Build 4 tool wrapper theo contract 7.2 — các tool gọi Qdrant local + API, không cần GPU nặng. Unit test từng tool độc lập | Máy cá nhân | 4 tool pass unit test, `QueryClassifier` accuracy đo trên 20 câu tay |
| 7 | Build AgentLoop state machine (7.1). Build AnswerSynthesizer (gọi LLM API) + CitationBinder | Máy cá nhân | Agent chạy end-to-end trên 10 câu hỏi mẫu, có citation hợp lệ |
| 8 | Build concept_filter (CUI, 6.4) tích hợp vào agent. Test multi-hop case thật. Xử lý circuit-breaker chống loop | Máy cá nhân | Agent xử lý đúng ≥ 1 case multi-hop thật end-to-end, log đầy đủ từng bước reasoning |

### Tuần 9–10 — M4 (Evaluation)

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 9 | Build eval_cases_custom (8.4). Build RetrievalEvaluator, FineGrainedEvaluator — chạy nhanh trên máy cá nhân vì chỉ query Qdrant đã có sẵn, không cần encode lại | Máy cá nhân | `eval_cases_v2_full.json`, script evaluator chạy được trên Lớp 1 |
| 10 | Build AnswerEvaluator (EM/F1 + LLM-as-judge qua API) + CitationEvaluator. Chạy full eval ~340 case trên `eval_cases_v2_full.json`. Chạy 6 ablation (8.3) — ablation 4 (BiomedCLIP vs CLIP) cần load lại model encode ảnh, ưu tiên chạy trên Kaggle nếu phải re-encode; nếu chỉ tái sử dụng vector đã lưu từ Tuần 4 thì chạy máy cá nhân là đủ | Máy cá nhân (chủ yếu) + Kaggle (nếu cần re-encode cho ablation) | `reports/eval_full_results.json`, `reports/ablation_table.md` với đủ 6 ablation |

### Tuần 11 — M5 (Demo + bắt đầu viết báo cáo)

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 11 | Build Streamlit/Gradio demo app — chạy local để test nhanh lặp lại. Quay thử 1 video demo dự phòng. Bắt đầu viết báo cáo (outline + phần Data + Architecture) | Máy cá nhân | App demo chạy local ổn định, outline báo cáo + 2 chương đầu |

### Tuần 12 — M5 hoàn thiện + Buffer

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 12 | Hoàn thiện báo cáo (Eval, Kết luận, Hạn chế). Làm slide bảo vệ. Chạy lại self-acceptance checklist (Phần 10) toàn bộ | Máy cá nhân | Báo cáo hoàn chỉnh, slide, checklist Phần 10 = PASS toàn bộ mục bắt buộc |

### Tuần 13+ (nếu có) — M6 Stretch + Buffer dự phòng

| Tuần | Việc | Môi trường | Artifact cuối tuần |
|---|---|---|---|
| 13 | Lấy mẫu 5 PDF, test text-layer-extraction trước khi quyết định OCR (4.7). Nếu cần OCR (PaddleOCR GPU mode), chạy batch trên Kaggle; chunk/index logic vẫn ở máy cá nhân | Máy cá nhân (logic) + Kaggle (OCR nếu cần) | `raw_pdfs` integrated vào text_index (nếu làm), hoặc ghi rõ lý do dừng nếu không khả thi |
| 14+ | Buffer cho rủi ro phát sinh ở bất kỳ giai đoạn trước (model chậm hơn dự kiến, bug khó debug, hết quota Kaggle giữa batch, v.v.) | Tuỳ tình huống | — |

> **Quy tắc quan trọng**: nếu đến cuối tuần 8 mà Agent (M3) chưa chạy được ít nhất single-hop ổn định, **dừng mở rộng feature mới**, dồn toàn bộ tuần 9 để fix M3 trước khi sang M4 — đo eval trên agent chưa ổn định sẽ cho số liệu vô nghĩa và tốn công làm lại.

> **Quy tắc về Kaggle quota**: trước mỗi lần định chạy batch lớn trên Kaggle (Tuần 4, Tuần 10, Tuần 13), kiểm tra quota GPU còn lại trong tuần ở Kaggle Settings. Nếu quota thấp, tách batch nhỏ hơn chạy nhiều session ngắn (có checkpoint, theo 3.5.4) thay vì 1 session 12h liên tục — tránh tình huống mất nửa batch giữa session vì hết giờ mà chưa kịp lưu.

---

## 10. Rubric tự nghiệm thu & Definition of Done

Dùng checklist này ở cuối mỗi milestone (self-graded) — đánh dấu PASS/FAIL từng dòng, không tự cho qua nếu chưa có artifact cụ thể chứng minh (file, số liệu, log).

### 10.1. DoD theo Module

**M1 — Data Pipeline**
- [ ] `unified_corpus.jsonl` tồn tại, tổng số chunk ≥ tổng số record gốc (vì có chunking, ít nhất bằng, thường nhiều hơn với mimic_cxr/bioasq)
- [ ] `image_manifest.jsonl` có đúng 48,892 ảnh (theo 2.1), 0 ảnh thiếu trên đĩa (verify lại bằng `os.path.exists` toàn bộ, không tin audit cũ)
- [ ] Vấn đề `medqa` duplicate đã verify rõ và ghi log (5.2)
- [ ] `bioasq` đã tách đúng `<answer>`/`<context>`, không còn raw marker lẫn trong text đã chunk
- [ ] Mọi `global_id` unique sau dedup

**M2a/M2b — Indexing**
- [ ] Qdrant có 2 collection `text_chunks` và `images`, đếm số point khớp với số chunk/ảnh ở M1
- [ ] Baseline Recall@5 text-dense, text-hybrid, image đã đo và đạt threshold tối thiểu ở 6.5 (hoặc có lý do rõ ràng nếu không đạt)
- [ ] Bảng so sánh BiomedCLIP vs CLIP gốc tồn tại với số liệu thật

**M3 — Agent**
- [ ] AgentLoop chạy được tối thiểu 1 case single-hop text-only, 1 case single-hop image-only, 1 case multi-hop thật end-to-end, có log đầy đủ từng state
- [ ] CitationBinder reject được citation giả khi test thử cố tình inject sai (negative test)
- [ ] Circuit-breaker chống loop đã test bằng cách ép 1 case khó để xem agent có dừng đúng ở budget 4 bước không

**M4 — Evaluation**
- [ ] `eval_cases_v2_full.json` có ≥ 275 + 30 (pathvqa) + 20 (multi-hop) + 15 (adversarial) ≈ 340 case
- [ ] Toàn bộ 6 ablation ở 8.3 đã chạy, có bảng số liệu, có nhận xét lý giải kết quả (không chỉ dán số)
- [ ] Có ít nhất 1 ablation cho kết quả "không như kỳ vọng ban đầu" được phân tích thẳng (không chỉ chọn ablation nào ra kết quả đẹp để báo cáo — điều này quan trọng cho tính trung thực khoa học và hội đồng đánh giá cao)

**M5 — Demo & Báo cáo**
- [ ] Demo app chạy được ít nhất 5 query mẫu live không lỗi (test trước ngày bảo vệ ≥ 2 ngày)
- [ ] Có video demo dự phòng (phòng lỗi mạng/model khi bảo vệ trực tiếp)
- [ ] Báo cáo có đủ: Đặt vấn đề, Phân tích dữ liệu, Kiến trúc, Chi tiết kỹ thuật, Thực nghiệm & Ablation, Hạn chế, Kết luận & hướng phát triển
- [ ] Slide ≤ 20 trang, có sơ đồ kiến trúc, có ít nhất 2 bảng số liệu ablation, có 1 slide riêng định nghĩa rõ "fine-grained nghĩa là gì trong đồ án này" (đề phòng câu hỏi hội đồng — đây gần như chắc chắn sẽ bị hỏi)

### 10.2. Câu hỏi tự phản biện trước khi nộp (Self Red-team)

Tự hỏi và tự trả lời được rõ ràng 5 câu sau trước ngày bảo vệ — nếu trả lời ấp úng câu nào, đó là dấu hiệu cần làm thêm:

1. "Nếu bỏ agent đi, dùng pipeline cứng route theo if-else, kết quả khác gì?" → phải có ablation 6 (8.3) trả lời được bằng số liệu, không chỉ bằng lời.
2. "Fine-grained ở đây hơn 'RAG thường' ở điểm cụ thể nào, đo bằng gì?" → trả lời bằng ablation 3 (8.3), chỉ ra rõ chunk-level vs document-level.
3. "Citation này có thể bị model bịa ra không?" → trả lời bằng cơ chế CitationBinder + số liệu CitationEvaluator (8.2).
4. "Tại sao chọn BiomedCLIP mà không phải model khác?" → trả lời bằng ablation 4, có số liệu so sánh thật, không phải chỉ vì "nó nổi tiếng".
5. "Hệ thống xử lý sai thế nào khi câu hỏi nằm ngoài phạm vi 5 dataset (vd hỏi về bệnh không có trong index)?" → trả lời bằng nhánh `out_of_domain` ở `QueryClassifier` (7.1) — phải demo được case này, không để hệ thống bịa câu trả lời khi không có dữ liệu.

### 10.3. Khi nào dừng và coi project "Done"

Project được coi là hoàn thành ở mức đủ để bảo vệ tốt khi: toàn bộ checklist M1–M5 ở 10.1 là PASS, và 5 câu hỏi ở 10.2 trả lời được rõ ràng có số liệu kèm theo. M6 (raw_pdfs) là phần cộng điểm, không phải điều kiện cần — không nên hy sinh chất lượng M1–M5 để chạy đua làm M6.

---

## Phụ lục A — Cấu trúc thư mục đề xuất

```
KS_Project_2/
├── data/                          # dữ liệu gốc (đã có sẵn, giữ nguyên)
│   ├── medqa/ bioasq/ vqa_rad/ pathvqa/ roco/ mimic_cxr/ raw_pdfs/
│   └── processed/
├── src/
│   ├── schema.py                  # CanonicalRecord, ToolResult, CandidateItem
│   ├── adapters/                  # 6 file, 1/dataset
│   ├── pipeline/                  # chunk.py, dedupe.py, build_image_manifest.py, validate_*.py
│   ├── indexing/                  # text_embedder.py, image_embedder.py, qdrant_client.py
│   ├── retrieval/                 # hybrid_text.py, image_retriever.py, concept_filter.py, reranker.py
│   ├── agent/                     # query_classifier.py, agent_loop.py, answer_synthesizer.py, citation_binder.py
│   ├── eval/                      # retrieval_eval.py, finegrained_eval.py, answer_eval.py, citation_eval.py, ablation_runner.py
│   └── app/                       # streamlit_app.py hoặc gradio_app.py
├── eval_data/
│   ├── eval_cases_final.json      # có sẵn
│   ├── eval_cases_custom.json     # tự bổ sung (8.4)
│   └── eval_cases_v2_full.json    # merged
├── reports/                       # m1_summary.json, m2_baseline.json, eval_full_results.json, ablation_table.md
├── logs/
├── docs/
│   ├── project-guide.md           # file này
│   ├── BAO_CAO.docx               # báo cáo cuối kỳ
│   └── SLIDE_BAO_VE.pptx
└── README.md
```

## Phụ lục B — Rủi ro đã nhận diện & phương án giảm thiểu

| Rủi ro | Khả năng | Tác động | Giảm thiểu |
|---|---|---|---|
| BiomedCLIP setup khó (model lớn, cần GPU) | Trung bình | Cao | Test load model ở Tuần 3 ngay, có phương án fallback CLIP gốc + ghi rõ trade-off trong báo cáo nếu phải fallback |
| Agent loop bị loop vô hạn khi demo live | Thấp (đã có circuit-breaker) | Cao (mất điểm khi bảo vệ) | Test kỹ case adversarial ở Tuần 8, có budget cứng 4 bước luôn enforce ở code, không bao giờ tắt |
| LLM API rate limit/cost khi eval 340 case | Trung bình | Trung bình | Cache kết quả theo `query_hash`, batch eval qua đêm, dùng model nhỏ hơn cho LLM-as-judge nếu cần |
| `raw_pdfs` OCR tốn thời gian vượt dự kiến | Cao (nếu cố làm) | Thấp (đã là stretch goal) | Giữ nguyên quyết định: M6 optional, có thể bỏ hoàn toàn mà không ảnh hưởng DoD chính |
| Hết quota GPU Kaggle giữa batch lớn (embedding ảnh, ablation) | Trung bình | Cao (mất tiến độ nếu không có checkpoint) | Luôn checkpoint sau mỗi N record (3.5.4), kiểm tra quota trước khi bắt đầu batch lớn, chia nhỏ batch theo nhiều session ngắn nếu quota tuần sắp hết |
| RTX 2050 4GB VRAM OOM khi thử BiomedCLIP/VLM local | Cao nếu cố chạy batch lớn local | Thấp (đã có kế hoạch fallback Kaggle) | Luôn test batch nhỏ (8-16) trên máy cá nhân trước để xác nhận code đúng, KHÔNG chạy full batch ảnh trên máy cá nhân — đẩy thẳng lên Kaggle theo 3.5.2 |
| Dữ liệu fine-grained thực ra không khác biệt nhiều so với coarse trong ablation 3 | Trung bình | Trung bình | Đây vẫn là kết quả khoa học hợp lệ — báo cáo trung thực kèm phân tích nguyên nhân (vd nếu chunk quá ngắn hoặc dataset đã sẵn ngắn) thay vì cố ép số liệu đẹp |

---

*Hết tài liệu. Cập nhật tài liệu này theo tiến độ thực tế — đây là living document, không phải bản kế hoạch tĩnh.*

