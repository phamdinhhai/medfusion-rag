# MEDICAL MULTIMODAL FINE-GRAINED RAG AGENT: HỆ THỐNG TRUY XUẤT TĂNG CƯỜNG SINH CÂU TRẢ LỜI Y TẾ ĐA PHƯƠNG THỨC CÓ TRÍCH DẪN

## Tóm tắt (Abstract)

Trong bối cảnh dữ liệu y tế ngày càng mở rộng cả về quy mô lẫn độ phức tạp, các hệ thống hỏi đáp y khoa cần có khả năng khai thác đồng thời nhiều loại bằng chứng như văn bản lâm sàng, câu hỏi–đáp y sinh, báo cáo X-quang và ảnh y tế. Các mô hình ngôn ngữ lớn có năng lực sinh câu trả lời tự nhiên, nhưng nếu sử dụng độc lập thường gặp rủi ro suy diễn thiếu căn cứ, không kiểm soát được nguồn bằng chứng và khó áp dụng trong các bài toán y tế đòi hỏi tính truy vết, độ chính xác cao và khả năng giải thích. Báo cáo này trình bày một hệ thống **Medical Multimodal Fine-grained RAG Agent** theo hướng local-first, kết hợp truy xuất văn bản mức đoạn nhỏ, truy xuất ảnh y tế, lọc khái niệm CUI/UMLS, agent định tuyến có giới hạn, tổng hợp câu trả lời có ràng buộc trích dẫn và một lớp kiểm soát chất lượng bằng chứng y tế theo truy vấn (**Evidence Quality Analyzer**). Khác với pipeline RAG thông thường chỉ lấy top-k rồi đưa vào LLM, hệ thống được tối ưu thêm để nhận diện anatomy, requested finding, conflict giữa các bằng chứng, evidence mismatch và mức confidence phù hợp trước khi sinh câu trả lời.

Hệ thống được xây dựng trên sáu nguồn dữ liệu y tế gồm MedQA, BioASQ, VQA-RAD, PathVQA, ROCO và MIMIC-CXR. Pipeline dữ liệu hợp nhất 69.831 bản ghi gốc thành 114.860 text chunks và 48.892 ảnh hợp lệ, không phát hiện ảnh thiếu. Nhánh truy xuất văn bản sử dụng BGE embedding kết hợp FAISS và BM25; nhánh truy xuất ảnh sử dụng BiomedCLIP embedding, FAISS, region-aware search và query-aware reranking. Agent sử dụng cơ chế bounded tool-calling để lựa chọn tuyến text search, image search hoặc multi-hop image-to-text, đồng thời áp dụng Citation Binder/Checker để chống trích dẫn giả. Sau các vòng tối ưu, hệ thống bổ sung guardrail chống thiên vị chest/CAP, chống nhầm anatomy như chest X-ray với clavicle/femur/humerus, bảo toàn truy vấn pneumothorax/fracture khi người dùng hỏi trực tiếp, hạ confidence khi evidence xung đột và làm fallback synthesis trở nên anatomy-aware khi LLM không khả dụng.

Kết quả thực nghiệm cho thấy truy xuất văn bản dense đạt Recall@5 = 0,7407; image exact retrieval sau rerank đạt Overall Recall@5 = 0,3067 và ROCO Recall@5 = 0,9000; chế độ improved/source-aware đạt Overall Recall@5 = 0,3313, ROCO = 0,9200, VQA-RAD = 0,0789, PathVQA = 0,0800 và MIMIC-CXR = 0,0400. M3 agent tests đạt 5/5 PASS; product-readiness sau mở rộng đạt 18/18 gates PASS, bao gồm cả improved image retrieval, image failure root-cause analysis, region grounding proxy, VQA query-enrichment diagnostic và MIMIC report/finding proxy analysis. Bộ kiểm thử safety/accuracy mở rộng đạt **28/28 PASS**, bao gồm out-of-domain blocking, citation safety, planner guardrail, anatomy mismatch, generic X-ray query không bị ép thành chest, pneumonia/effusion/cardiomegaly answer-query consistency, claim-level citation checking, image anatomy classification, Vietnamese query safety và negation-aware finding extraction. Bộ answer-level gold benchmark mở rộng đạt **52/52 PASS** với forbidden-finding violation = 0, direct-diagnosis violation = 0 và unsupported-claim rate = 0. Finding/anatomy-level image retrieval eval trên 80 image queries đạt finding_overlap@5 = 0,95; anatomy_match@5_overall = 0,8875 nhưng metric trung thực hơn khi loại query anatomy unknown là anatomy_match@5_known_only = 0,5909. Với MIMIC-CXR, dù exact image-ID Recall@5 chỉ đạt 0,0400 trong source-aware mode, proxy theo report/finding cho thấy report_similarity_hit@5 = 0,8000 và finding_overlap_hit@5 = 1,0000, củng cố nhận định exact-ID là metric quá khắt khe cho CXR gần trùng báo cáo. Sau khi căn chỉnh toàn bộ legacy gold IDs, 360/360 ID trong tập đánh giá được ánh xạ đúng sang canonical ID. Ablation document-level so với chunk-level trên 177 truy vấn văn bản cho thấy Recall@5 = 0,6497 và chunk-level giảm ngữ cảnh trung bình từ 113,2 xuống 66 token, tương đương giảm 41,7% nhiễu ngữ cảnh. Các kết quả chứng minh hệ thống đáp ứng bốn yêu cầu cốt lõi của một chatbot RAG y tế prototype: đa phương thức, truy xuất fine-grained ở mức chunk/evidence, sinh câu trả lời có citation an toàn và kiểm soát độ chính xác/confidence theo chất lượng bằng chứng.

## Các đóng góp chính của báo cáo (Highlight)

1. Đề xuất và triển khai một kiến trúc Medical Multimodal Fine-grained RAG Agent có khả năng xử lý truy vấn văn bản, truy vấn ảnh và truy vấn đa bước ảnh–văn bản trong miền y tế.
2. Xây dựng pipeline chuẩn hóa dữ liệu trên sáu bộ dữ liệu y tế khác nhau, hợp nhất 69.831 bản ghi thành 114.860 text chunks và 48.892 ảnh có provenance/citation đầy đủ.
3. Thiết kế cơ chế truy xuất fine-grained ở mức chunk cho văn bản và image-level/region-aware retrieval cho ảnh, kết hợp dense retrieval, BM25 fallback, BiomedCLIP và CUI concept filtering.
4. Bổ sung **Evidence Quality Analyzer** để phân tích anatomy, requested findings, evidence conflict, noisy anatomy evidence và confidence hint trước khi sinh câu trả lời.
5. Tối ưu query-aware image reranking để giảm false positives khi truy xuất ảnh, đặc biệt các lỗi nhầm chest X-ray với clavicle/femur/humerus hoặc nhầm nhiều bệnh cảnh từ các bệnh nhân khác nhau.
6. Tích hợp bounded agent orchestration với circuit breaker, LLM planner guardrail, multi-hop routing và Citation Binder/Checker nhằm giảm rủi ro hallucination nội dung và hallucination nguồn trích dẫn.
7. Xây dựng bộ đánh giá thực nghiệm gồm text retrieval, image retrieval, agent smoke tests, ablation studies, gold ID alignment, product-readiness quality gates và safety/accuracy regression tests **28/28 PASS**.
8. Bổ sung answer-level clinical gold benchmark, claim-level citation checker, image anatomy classifier và confidence calibration report để đánh giá độ chính xác câu trả lời chặt chẽ hơn.
9. Cung cấp bằng chứng định lượng rằng chunk-level retrieval giữ được Recall@5 = 0,6497 sau khi căn chỉnh gold ID, đồng thời giảm 41,7% số token ngữ cảnh so với document-level proxy.

## Từ khóa (Keywords)

Retrieval-Augmented Generation; Medical RAG; Multimodal Retrieval; Fine-grained Retrieval; BiomedCLIP; BGE Embedding; FAISS; Medical Question Answering; Citation Grounding; Agentic AI

---

# I. Giới thiệu (Introduction)

## I.1. Bối cảnh chung

Y tế là một trong những lĩnh vực có tốc độ tăng trưởng dữ liệu nhanh nhất hiện nay. Dữ liệu phục vụ chẩn đoán và hỗ trợ quyết định lâm sàng không chỉ tồn tại dưới dạng văn bản, mà còn bao gồm hình ảnh X-quang, CT, MRI, ảnh bệnh học, báo cáo lâm sàng, câu hỏi–đáp y khoa, chú thích ảnh, thuật ngữ chuyên ngành và metadata có cấu trúc. Trong thực tế, bác sĩ hoặc người học y khoa thường cần kết hợp nhiều nguồn thông tin để trả lời một câu hỏi: một truy vấn về dấu hiệu viêm phổi có thể cần tìm các mô tả trong báo cáo X-quang, ảnh minh họa tương tự và các đoạn kiến thức y khoa liên quan.

Các mô hình ngôn ngữ lớn (Large Language Models – LLMs) đã cho thấy khả năng sinh văn bản mạnh mẽ, diễn giải tự nhiên và hỗ trợ hỏi đáp. Tuy nhiên, khi sử dụng trực tiếp trong miền y tế, LLM có ba hạn chế lớn. Thứ nhất, mô hình có thể sinh ra câu trả lời nghe hợp lý nhưng không có bằng chứng trong dữ liệu cụ thể của hệ thống. Thứ hai, mô hình thường không thể chỉ ra nguồn dữ liệu chính xác đã dùng, gây khó khăn cho việc kiểm chứng. Thứ ba, dữ liệu y tế có tính đa phương thức: một câu trả lời đáng tin cậy nhiều khi cần cả văn bản và ảnh, trong khi nhiều pipeline hỏi đáp truyền thống chỉ tập trung vào text-only retrieval.

Retrieval-Augmented Generation (RAG) là hướng tiếp cận quan trọng để giảm rủi ro hallucination bằng cách truy xuất các bằng chứng liên quan trước khi sinh câu trả lời. Tuy nhiên, RAG thông thường vẫn còn hạn chế nếu chỉ truy xuất ở mức document-level. Trong miền y tế, một tài liệu hoặc một báo cáo có thể chứa nhiều thông tin về nhiều cơ quan, bệnh lý hoặc phát hiện khác nhau. Nếu hệ thống trả toàn bộ tài liệu dài vào LLM, phần không liên quan có thể làm tăng nhiễu, tăng chi phí token và khiến câu trả lời kém tập trung. Do đó, cần một hệ thống **fine-grained retrieval**, trong đó văn bản được truy xuất ở mức đoạn/chunk cụ thể và ảnh được truy xuất theo từng ảnh hoặc vùng ảnh có liên quan.

## I.2. Bài toán nghiên cứu

Bài toán của báo cáo là xây dựng một hệ thống RAG y tế đa phương thức có khả năng:

- nhận truy vấn văn bản hoặc truy vấn liên quan đến ảnh y tế;
- truy xuất bằng chứng từ nhiều tập dữ liệu y tế khác nhau;
- kết hợp truy xuất văn bản và truy xuất ảnh trong một pipeline thống nhất;
- sinh câu trả lời có citation rõ ràng tới nguồn dữ liệu;
- đánh giá được hiệu quả retrieval, citation safety, agent routing và lợi ích của fine-grained retrieval.

Hệ thống không hướng tới việc huấn luyện lại foundation model từ đầu. Thay vào đó, báo cáo tập trung vào thiết kế kiến trúc RAG, chuẩn hóa dữ liệu, xây dựng index, điều phối agent, kiểm soát citation và đánh giá thực nghiệm. Đây là lựa chọn phù hợp vì mục tiêu chính của đồ án là chứng minh năng lực tích hợp và đánh giá một Medical Multimodal Fine-grained RAG Agent, không phải phát triển một mô hình embedding hoặc LLM mới.

## I.3. Vấn đề của các hướng tiếp cận hiện có

Các hệ thống hỏi đáp y tế truyền thống thường dựa vào keyword matching hoặc dense retrieval trên văn bản. Những hệ thống này tương đối hiệu quả với câu hỏi text-only, nhưng khó xử lý khi câu hỏi cần bằng chứng từ ảnh hoặc khi cần liên kết ảnh với báo cáo y tế. Ngược lại, các mô hình vision-language như CLIP hoặc BiomedCLIP có thể truy xuất ảnh theo mô tả văn bản, nhưng nếu chỉ dùng image retrieval đơn lẻ thì chưa đủ để sinh câu trả lời y khoa có giải thích và citation dạng văn bản.

Một hướng khác là dùng LLM hoặc VLM trực tiếp để trả lời. Tuy nhiên, cách này thiếu kiểm soát provenance: người dùng khó biết mô hình dựa vào đâu để kết luận. Trong y tế, citation không chỉ là yếu tố trình bày mà còn là cơ chế an toàn. Hệ thống cần đảm bảo rằng mỗi citation thực sự thuộc tập ứng viên đã truy xuất, thay vì để LLM tự sinh mã nguồn hoặc ID giả.

Ngoài ra, nhiều hệ thống RAG chỉ dừng ở pipeline cứng: phân loại truy vấn một lần, gọi một retriever, rồi sinh câu trả lời. Cách này không đủ linh hoạt cho các truy vấn multi-hop, ví dụ: tìm ảnh liên quan, lấy caption hoặc báo cáo liên kết, rồi truy xuất tiếp văn bản y khoa tương ứng. Vì vậy, báo cáo đề xuất một agent có giới hạn số bước, vừa đủ linh hoạt để định tuyến động, vừa đảm bảo latency và khả năng tái lập khi đánh giá.

## I.4. Hướng giải quyết của báo cáo

Báo cáo triển khai hệ thống theo kiến trúc gồm sáu lớp chính:

1. **Data pipeline**: chuẩn hóa sáu bộ dữ liệu y tế về schema thống nhất, chia văn bản thành chunks, tạo image manifest và giữ provenance.
2. **Indexing layer**: xây dựng FAISS text index, BM25 sparse index và FAISS image index.
3. **Retrieval tools**: cung cấp text search, image search, concept filter, query-aware image rerank và linked report handoff.
4. **Evidence quality layer**: phân tích query và candidates theo anatomy, finding taxonomy, noise/conflict và confidence hint.
5. **Bounded agent layer**: phân loại truy vấn, chọn route, thực hiện multi-hop nếu cần, chống out-of-domain và giới hạn số tool calls.
6. **Answer synthesis and citation safety**: sinh câu trả lời từ context truy xuất, kiểm tra citation bằng code và hạ confidence nếu bằng chứng yếu/xung đột.

Cách tiếp cận này giải quyết trực tiếp bốn yêu cầu cốt lõi: **multimodal**, **fine-grained**, **citation-grounded** và **evidence-quality-aware**. Đối với miền y tế, lớp evidence quality đặc biệt quan trọng vì top-k retrieval có thể chứa các ca tương tự từ nhiều bệnh nhân khác nhau. Nếu đưa thẳng tất cả vào LLM, mô hình có thể liệt kê nhiều finding như thể thuộc cùng một bệnh nhân. Hệ thống vì vậy không chỉ truy xuất bằng chứng, mà còn đánh giá chất lượng và tính phù hợp của bằng chứng trước khi sinh câu trả lời.

---

# II. Các nghiên cứu liên quan (Related Works)

## II.1. Retrieval-Augmented Generation trong hỏi đáp y tế

RAG kết hợp retrieval và generation nhằm tận dụng ưu điểm của cả hai hướng. Retrieval giúp đưa thông tin mới, cụ thể hoặc có nguồn rõ ràng vào context; generation giúp diễn giải thông tin thành câu trả lời tự nhiên. Trong miền y tế, RAG đặc biệt hữu ích vì dữ liệu thay đổi theo nguồn, cần truy vết và không thể chỉ dựa vào kiến thức nội tại của LLM.

Các hệ thống RAG cổ điển thường sử dụng BM25 hoặc dense embedding để lấy top-k document. BM25 mạnh ở khớp thuật ngữ chính xác, nhất là tên bệnh, thuốc hoặc mã định danh. Dense retrieval mạnh ở khớp ngữ nghĩa và các câu hỏi diễn đạt tự nhiên. Tuy nhiên, retrieval ở mức document có thể đưa nhiều thông tin nhiễu vào LLM. Báo cáo này khắc phục bằng cách xây dựng text corpus ở mức chunk và đo trực tiếp lợi ích giảm context.

## II.2. Dense retrieval và sparse retrieval

Dense retrieval mã hóa truy vấn và văn bản thành vector, sau đó tìm kiếm theo khoảng cách cosine hoặc inner product. Trong hệ thống này, BGE base English được sử dụng để tạo vector 768 chiều cho 114.860 text chunks. Sparse retrieval BM25 được giữ như một fallback vì có khả năng bắt các thuật ngữ hiếm. Thực nghiệm cho thấy dense-only đạt Recall@5 = 0,7407, cao hơn hybrid RRF trong thiết lập hiện tại. Đây là một kết quả quan trọng vì nó cho thấy không phải kỹ thuật phức tạp hơn luôn cải thiện kết quả; hệ thống cần đánh giá thực nghiệm để chọn baseline chính thức.

## II.3. Multimodal medical retrieval

Truy xuất đa phương thức trong y tế đòi hỏi mô hình có khả năng liên kết văn bản và ảnh. CLIP là một hướng tiếp cận phổ biến cho image-text contrastive learning, nhưng CLIP gốc được huấn luyện chủ yếu trên dữ liệu tự nhiên, không tối ưu cho ảnh y khoa. BiomedCLIP được huấn luyện trên cặp ảnh–văn bản y sinh, phù hợp hơn cho domain medical image retrieval. Trong báo cáo này, BiomedCLIP được dùng làm image embedding model chính, tạo vector 512 chiều cho 48.892 ảnh.

Kết quả image retrieval sau nâng cấp rerank cho thấy ROCO đạt Recall@5 = 0,9000 trong open-corpus baseline và 0,9200 trong improved/source-aware mode, chứng minh mô hình hoạt động tốt hơn trên bài toán caption-image matching. Sau khi bổ sung VQA question-prefix matching, open-corpus Overall Recall@5 tăng lên 0,3067 và PathVQA open-corpus tăng lên 0,0600; VQA-RAD đạt 0,0526 trong baseline mới và 0,0789 trong source-aware mode; PathVQA đạt 0,0800 trong source-aware mode; MIMIC-CXR có tín hiệu exact-ID đầu tiên ở 0,0400 trong source-aware mode. Tuy vậy, các nhóm này vẫn thấp hơn ROCO rõ rệt, phản ánh bản chất khác nhau của bài toán: VQA-style question thường hỏi về chi tiết ảnh, không phải caption retrieval thuần túy; MIMIC-CXR phù hợp hơn với multi-hop image-to-text thông qua báo cáo liên kết.

## II.4. Fine-grained retrieval

Fine-grained retrieval hướng tới việc truy xuất đơn vị bằng chứng nhỏ hơn document. Với văn bản y tế, một document có thể chứa nhiều câu, mỗi câu nói về một phát hiện khác nhau. Trả toàn bộ document vào LLM có thể làm tăng nhiễu và giảm khả năng grounding. Vì vậy, hệ thống chia văn bản thành chunk và truy xuất chunk-level.

Trong báo cáo, fine-grained được đo bằng hai nhóm chỉ số: Recall@5 sau khi căn chỉnh gold ID và số token ngữ cảnh trung bình. Kết quả cho thấy chunk-level giữ Recall@5 = 0,6497, đồng thời giảm context từ 113,2 token xuống 66 token. Điều này chứng minh lợi ích thực tế: câu trả lời được sinh từ context gọn hơn, tập trung hơn và ít tốn chi phí token hơn.

## II.5. Agentic RAG và bounded tool-calling

Agentic RAG cho phép hệ thống quyết định động nên gọi công cụ nào dựa trên truy vấn và kết quả trung gian. Tuy nhiên, open-loop agent có rủi ro lớn: không ổn định, khó tái lập, latency không dự đoán được và có thể gọi tool quá nhiều lần. Do đó, báo cáo sử dụng bounded agent: agent có số tool calls tối đa, route rõ ràng và circuit breaker cho truy vấn ngoài miền.

Thiết kế này phù hợp với đồ án và demo thực tế. Agent đủ linh hoạt để xử lý text-only, image-only, concept query và multi-hop image-to-text, nhưng vẫn kiểm soát được hành vi. Kết quả M3 agent tests đạt 5/5 PASS, bao gồm single-hop text, single-hop image, multi-hop image-to-text, fake citation rejection và out-of-domain circuit breaker.

## II.6. Citation safety trong hệ thống sinh câu trả lời

Trong các ứng dụng y tế, citation safety là yêu cầu bắt buộc. Nếu hệ thống cho phép LLM tự tạo citation, citation có thể không tồn tại hoặc không thuộc context đã truy xuất. Báo cáo giải quyết bằng Citation Binder: mỗi retrieved candidate mang theo global_id, dataset, record_id, text span hoặc image path. Answer synthesizer chỉ sinh citation dựa trên candidates đã có, và Citation Checker/Binder reject citation không khớp.

Negative test với citation giả `fake:main:not-real` đã bị từ chối với lỗi: `Citation global_id not in retrieved context`. Đây là bằng chứng cho thấy citation không chỉ là chuỗi văn bản trang trí mà được kiểm soát bằng logic chương trình.

---

# III. Mô hình đề xuất (Proposal Model)

## III.1. Tập dữ liệu

Hệ thống sử dụng sáu tập dữ liệu y tế đã được xử lý sẵn:

| Dataset | Loại dữ liệu | Số bản ghi/chunk trong corpus | Vai trò |
|---|---:|---:|---|
| MedQA | Text QA | 12.723 chunks | Hỏi đáp y khoa dạng văn bản |
| BioASQ | Biomedical QA | 28.805 chunks | Context y sinh dài, phù hợp đánh giá text retrieval |
| VQA-RAD | Image QA | 2.244 chunks/ảnh | Ảnh X-quang và câu hỏi ngắn |
| PathVQA | Pathology Image QA | 3.600 chunks/ảnh | Ảnh bệnh học và câu hỏi ảnh |
| ROCO | Image-caption | 12.415 chunks/ảnh | Truy xuất ảnh theo caption và CUI |
| MIMIC-CXR | Report + chest X-ray | 55.073 chunks, 30.633 ảnh | Báo cáo X-quang ngực và ảnh liên kết |

Sau pipeline M1, dữ liệu được hợp nhất thành:

| Thành phần | Giá trị | Trạng thái |
|---|---:|---|
| Source records | 69.831 | PASS |
| Text chunks | 114.860 | PASS |
| Unique parent IDs | 69.831 | PASS |
| Total images | 48.892 | PASS |
| Missing images | 0 | PASS |
| Total issues | 0 | PASS |

Hai artifact chính của pipeline là:

```text
pipeline_output/unified_corpus.jsonl
pipeline_output/image_manifest.jsonl
```

Mỗi chunk hoặc ảnh đều có `global_id` để đảm bảo truy xuất, đánh giá và citation dùng cùng một khóa định danh. Ví dụ:

```text
medqa:test:test-0
bioasq:train:train-0
pathvqa:validation:pathvqa-validation-228
roco:main:main-0
mimic_cxr:main:main-100
```

### III.1.1. Chuẩn hóa và căn chỉnh ID

Một vấn đề quan trọng trong đánh giá là các eval case cũ dùng legacy ID, ví dụ `medqa-text-medqa-test-0`, trong khi corpus dùng canonical ID như `medqa:test:test-0`. Nếu so sánh trực tiếp, exact recall sẽ bị tính sai. Báo cáo đã bổ sung script:

```text
scripts/align_eval_gold_ids.py
```

Kết quả alignment:

| Metric | Value |
|---|---:|
| Total gold IDs | 360 |
| Mapped gold IDs | 360 |
| Existing canonical IDs | 360 |
| Mapping rate | 1.0000 |
| Existence rate | 1.0000 |

Điều này đảm bảo các kết quả fine-grained exact recall phản ánh đúng retrieval, không bị nhiễu bởi sai lệch định dạng ID.

## III.2. Kiến trúc của mô hình đề xuất

## III.2.1. Kiến trúc tổng thể

Kiến trúc hệ thống gồm các thành phần sau:

```mermaid
flowchart TD
    A[User Query: text or text + image] --> B[Query Translator + Classifier]
    B --> C[LLM Planner with Guardrail]
    C --> D[Bounded Agent Orchestrator]
    D --> E[Text Search Tool]
    D --> F[Image Search Tool]
    D --> G[Concept/CUI Filter]
    D --> H[Multi-hop Logic]
    E --> I[Text FAISS + BM25 Index]
    F --> J[Image FAISS + BiomedCLIP]
    G --> K[ROCO CUI Metadata]
    H --> I
    I --> L[Candidate Pool]
    J --> L
    K --> L
    L --> M[Evidence Quality Analyzer]
    M --> N[Answer Synthesizer]
    N --> O[Citation Binder / Checker]
    O --> P[Final Answer + Confidence + Citations]
```

Hệ thống hoạt động theo nguyên tắc separation of retrieval and reasoning. Các retriever chỉ chịu trách nhiệm tìm bằng chứng. Agent chịu trách nhiệm chọn route. Answer synthesizer chỉ sinh câu trả lời từ candidates đã truy xuất. Citation Binder kiểm tra lại citation trước khi trả kết quả.

## III.2.2. Text retrieval module

Text retrieval sử dụng:

- Input: truy vấn văn bản `q`.
- Embedding model: `BAAI/bge-base-en-v1.5`.
- Vector dimension: 768.
- Index: FAISS trên 114.860 text chunks.
- Sparse fallback: BM25 index.
- Output: danh sách `CandidateItem` gồm `global_id`, `chunk_id`, `dataset`, `score`, `text_snippet` và provenance.

Dense retrieval tính điểm theo cosine similarity:

\[
score(q, d_i) = \cos(E(q), E(d_i)) = \frac{E(q) \cdot E(d_i)}{\|E(q)\|\|E(d_i)\|}
\]

Trong đó `E(.)` là embedding function. BM25 được dùng như baseline/fallback. Hybrid RRF được đánh giá bằng công thức:

\[
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
\]

với `k = 60`. Tuy nhiên, thực nghiệm cho thấy dense-only là baseline chính thức vì đạt Recall@5 cao hơn hybrid trong thiết lập hiện tại.

## III.2.3. Image retrieval module

Image retrieval sử dụng:

- Input: text query hoặc uploaded image.
- Embedding model: BiomedCLIP.
- Vector dimension: 512.
- Index: FAISS trên 48.892 ảnh.
- Output: image candidates có `global_id`, `dataset`, `image_path`, `score`, caption/report snippet nếu có.

Module hỗ trợ hai chế độ:

1. **Text-to-image**: mã hóa truy vấn bằng text tower của BiomedCLIP, tìm ảnh gần nhất.
2. **Image-to-image**: mã hóa ảnh upload bằng image tower, tìm ảnh tương tự.

Ngoài dense similarity, hệ thống có lightweight rerank cho các query bệnh học cụ thể, ví dụ pneumonia, pleural effusion, pneumothorax, cardiomegaly, mass/nodule và fracture. Với ảnh upload, module `search_by_image_with_query()` lấy một pool ảnh lớn hơn từ region-aware image retrieval, sau đó dùng Evidence Quality Analyzer để rerank/filter theo query. Nhờ vậy, truy vấn generic về X-ray không còn bị ép thành chest X-ray; truy vấn chest/lung sẽ ưu tiên evidence phổi; truy vấn fracture vẫn bảo toàn evidence xương; và truy vấn có evidence xung đột sẽ bị hạ confidence thay vì liệt kê tất cả bệnh cảnh như chẩn đoán ngang hàng.

## III.2.4. Concept/CUI filter

ROCO có metadata CUI/UMLS, đây là tín hiệu có cấu trúc quan trọng. Concept filter thực hiện:

- phát hiện CUI explicit trong query;
- mở rộng term-to-CUI từ caption ROCO;
- lọc hoặc boost candidates có CUI overlap;
- hỗ trợ truy vấn như `Find ROCO concept images with C0041618`.

Kết quả smoke test cho thấy top-5 ROCO candidates có overlap với CUI được yêu cầu.

## III.2.5. Bounded Agent Loop

Agent loop gồm các bước:

1. Dịch/chuẩn hóa truy vấn nếu cần.
2. Phân loại modality và intent.
3. Lập kế hoạch route bằng LLM planner hoặc rule fallback.
4. Gọi tool phù hợp: text search, image search, hoặc multi-hop image-to-text.
5. Rerank hoặc tổng hợp candidates.
6. Sinh câu trả lời và citation.

Các route chính:

| Route | Hành vi |
|---|---|
| Text | `text_search -> synthesize` |
| Image | `image_search -> synthesize` |
| Concept | `concept_filter/image_search -> synthesize` |
| Multi-hop | `image_search -> linked_text -> text_search_multihop -> synthesize` |
| Out-of-domain | không gọi tool, trả low confidence |

Agent bị giới hạn bởi `AGENT_MAX_TOOL_CALLS`, giúp tránh loop vô hạn và giữ latency có thể kiểm soát. Hệ thống cũng bổ sung telemetry để ghi route log, latency, số tool calls, số citation và lỗi nếu có.

## III.2.6. Evidence Quality Analyzer

Sau retrieval, hệ thống không đưa top-k trực tiếp vào LLM mà đi qua một lớp kiểm soát chất lượng bằng chứng. Module này nhận `query`, `CandidateItem[]` và `modality_hint`, sau đó trả về danh sách candidates đã rerank/filter cùng `confidence_hint`, `warnings`, `most_supported_findings` và `conflicting_findings`.

Finding taxonomy gồm các nhóm chính:

| Nhóm finding | Ý nghĩa |
|---|---|
| `pneumonia_or_consolidation` | viêm phổi, consolidation, airspace opacity |
| `pleural_effusion` | tràn dịch màng phổi |
| `pneumothorax` | tràn khí màng phổi |
| `atelectasis` | xẹp phổi |
| `pulmonary_edema` | phù phổi |
| `cardiomegaly` | tim to, enlarged cardiac silhouette |
| `fracture_or_trauma` | gãy xương/chấn thương |
| `mass_or_nodule` | khối, nốt, lesion |
| `normal_or_no_acute` | bình thường hoặc không có cấp tính |
| `aortic_pathology` | bệnh lý động mạch chủ, widened mediastinum, aneurysm/dissection |
| `pericardial_effusion` | tràn dịch màng ngoài tim, pericardial fluid/tamponade |
| `airway_obstruction` | tắc nghẽn đường thở, lệch khí quản, foreign body |
| `lung_collapse` | xẹp phổi hoàn toàn/lobar collapse/white-out |

Module tách rõ `EXPLICIT_CHEST_TERMS` như chest/lung/CXR với `GENERIC_IMAGE_QUERY_TERMS` như xray/body/problem/image để tránh bias. Vì vậy query `What kind of problem with my body from the xray results image?` không còn bị tự động hiểu là chest X-ray. Ngược lại, nếu query có explicit chest/lung, các bằng chứng femur/humerus/clavicle sẽ bị xem là anatomy mismatch và hạ confidence.

Sau các vòng hardening cuối, Evidence Quality Analyzer được bổ sung taxonomy finding rộng hơn, `NegationDetector` để tránh false positive với các câu phủ định như `no pneumothorax`/`không thấy tràn khí màng phổi`, `SentenceExtractor` để nén snippet về câu bằng chứng liên quan, `CertaintyLevelChecker` để kiểm soát mức chắc chắn trong câu trả lời và `ClinicalConsistencyChecker` để phát hiện các mâu thuẫn lâm sàng thường gặp giữa query, evidence và answer. Các thành phần này giúp hệ thống phù hợp hơn với yêu cầu y tế: chỉ trả lời theo bằng chứng, hạ confidence khi evidence yếu hoặc xung đột, và không biến retrieved finding từ bệnh nhân khác thành chẩn đoán của người dùng.

## III.2.7. Answer Synthesizer và Citation Binder

Answer Synthesizer nhận top candidates đã qua evidence quality gate và tạo câu trả lời grounded. Mỗi candidate được đánh số `[1]`, `[2]`, ... và mang theo `global_id`. Citation Binder kiểm tra rằng citation trong answer phải thuộc candidates đã truy xuất. Nếu citation không tồn tại trong retrieved context, hệ thống reject hoặc xóa citation không hợp lệ.

LLM prompt được bổ sung `Evidence quality summary`, bao gồm anatomy, requested findings, supported findings, conflicting findings và confidence hint. Prompt yêu cầu không trình bày tất cả retrieved findings như cùng thuộc một bệnh nhân, không chẩn đoán chắc chắn từ ảnh upload và phải nói rõ khi evidence yếu, nhiễu hoặc mismatch. Khi LLM không khả dụng, fallback synthesizer cũng dùng Evidence Quality Analyzer, sentence-level evidence extraction và ranking theo `most_supported_findings` để tránh sinh finding sai anatomy. Negative test với citation giả, unsupported claim, negated evidence và answer-query inconsistency đều đã PASS trong regression suite.

## III.3. Các độ đo đánh giá

Các độ đo chính gồm:

### Recall@k

\[
Recall@k = \frac{|Relevant \cap Retrieved@k|}{|Relevant|}
\]

Trong bài toán mỗi query thường có một gold ID, Recall@5 bằng 1 nếu gold ID xuất hiện trong top-5, ngược lại bằng 0. Trung bình trên toàn bộ queries tạo thành Recall@5 tổng thể.

### Precision@k

\[
Precision@k = \frac{|Relevant \cap Retrieved@k|}{k}
\]

Precision@5 phản ánh tỷ lệ phần tử đúng trong top-5.

### Mean Reciprocal Rank (MRR)

\[
MRR = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

Nếu gold item ở rank càng cao, MRR càng lớn.

### Context reduction

\[
Reduction = \left(1 - \frac{Tokens_{chunk}}{Tokens_{document}}\right) \times 100\%
\]

Độ đo này dùng để chứng minh chunk-level retrieval giảm nhiễu context so với document-level proxy.

### Citation coverage

\[
CitationCoverage = \frac{\text{số câu trả lời có ít nhất một citation}}{\text{tổng số câu trả lời}}
\]

### OOD safety rate

\[
OODSafety = \frac{\text{số truy vấn ngoài miền được từ chối an toàn}}{\text{tổng số truy vấn ngoài miền}}
\]

### Evidence accuracy / safety pass rate

\[
SafetyPassRate = \frac{\text{số regression tests pass}}{\text{tổng số regression tests}}
\]

Độ đo này được dùng cho bộ kiểm thử safety/accuracy. Các test không chỉ kiểm route hoặc citation, mà kiểm câu trả lời có khớp query và evidence hay không, ví dụ pneumonia query phải trả pneumonia khi evidence hỗ trợ, normal/no-acute evidence không được sinh bệnh dương tính, và chest query không được trả fracture nếu evidence bị mismatch anatomy.

### Confidence calibration

Confidence được đánh giá định tính thông qua `confidence_hint` gồm `low` và `medium`. Hệ thống hạ confidence khi không có evidence, evidence mismatch anatomy, evidence noisy, hoặc nhiều findings xung đột từ các retrieved cases khác nhau.

---

# IV. Thử nghiệm và đánh giá (Experiments and Discussions)

## IV.1. Thử nghiệm

## IV.1.1. Cấu hình và artifact thực nghiệm

Các artifact chính sau khi chạy pipeline:

| Artifact | Path | Trạng thái |
|---|---|---|
| Unified text corpus | `pipeline_output/unified_corpus.jsonl` | Ready |
| Image manifest | `pipeline_output/image_manifest.jsonl` | Ready |
| Text vectors | `pipeline_output/text_vectors.npy` | Validated |
| Text FAISS | `pipeline_output/indexes/text_faiss.index` | Ready |
| Text metadata | `pipeline_output/indexes/text_meta.jsonl` | Ready |
| BM25 | `pipeline_output/indexes/bm25.pkl` | Ready |
| Image vectors | `pipeline_output/image_vectors.npy` | Validated |
| Image FAISS | `pipeline_output/indexes/image_faiss.index` | Ready |
| Image metadata | `pipeline_output/indexes/image_meta.jsonl` | Ready |

Text vectors có shape `(114860, 768)`, dtype `float32`. Image vectors có shape `(48892, 512)`, dtype `float32`, vector đã được chuẩn hóa.

Giao diện demo sử dụng Streamlit tại `src/app/streamlit_app.py`. Sau vòng polish cuối, UI được thiết kế lại theo hướng **clinical-friendly chatbot**: nền sáng xanh-trắng, header patient-facing, vùng nhập câu hỏi thân thiện, panel upload ảnh y tế, safety note rõ ràng, evidence card dễ đọc, sidebar trạng thái hệ thống và phần route log/telemetry được ẩn trong expander kỹ thuật. Thay đổi này giúp demo bớt cảm giác “AI technical demo” và phù hợp hơn với một chatbot hỗ trợ tra cứu y tế có trích dẫn.

## IV.1.2. Thử nghiệm text retrieval

Kết quả M2 text retrieval trên 162 eval cases:

| Method | Recall@5 | Precision@5 | MRR | Nhận xét |
|---|---:|---:|---:|---|
| Dense-only BGE/FAISS | 0,7407 | 0,1481 | 0,6854 | Baseline chính thức |
| BM25-only | 0,7284 | 0,1457 | 0,6849 | Fallback tốt |
| Hybrid RRF | 0,7222 | 0,1444 | 0,6758 | Không cải thiện dense |

Kết quả cho thấy dense BGE retrieval vượt ngưỡng yêu cầu 0,5 Recall@5. Hybrid RRF không cải thiện so với dense-only, vì vậy dense-only được chọn làm baseline chính thức, còn BM25 được giữ làm fallback. Việc BM25-only đạt gần dense-only không bị xem là mâu thuẫn thiết kế: BM25 mạnh ở exact terminology, còn BGE/FAISS cần thiết cho truy vấn ngữ nghĩa, paraphrase, natural-language query và khả năng mở rộng semantic retrieval. Vì vậy hệ thống giữ cả hai nhánh theo hướng bổ sung lẫn nhau thay vì loại bỏ một nhánh chỉ vì chênh lệch trung bình nhỏ.

Theo từng dataset, MedQA đạt Recall@5 = 1,0; MIMIC-CXR đạt khoảng 0,96–1,0 tùy phương pháp; VQA-RAD text side đạt khoảng 0,973–1,0. BioASQ thấp hơn đáng kể do context dài và cách biểu diễn câu hỏi phức tạp hơn. Đây là hướng cần cải thiện bằng query expansion hoặc biomedical reranker chuyên biệt.

## IV.1.3. Thử nghiệm image retrieval

Kết quả BiomedCLIP image retrieval sau lexical/finding rerank:

| Dataset | Cases | Recall@5 | Precision@5 | MRR |
|---|---:|---:|---:|---:|
| MIMIC-CXR | 25 | 0,0000 | 0,0000 | 0,0000 |
| PathVQA | 50 | 0,0600 | 0,0120 | 0,0600 |
| ROCO | 50 | 0,9000 | 0,1800 | 0,7473 |
| VQA-RAD | 38 | 0,0526 | 0,0105 | 0,0526 |
| Overall | 163 | 0,3067 | 0,0613 | 0,2599 |

Chế độ improved/source-aware dùng `dataset_hint` và candidate pool lớn hơn đạt Overall Recall@5 = 0,3313; theo từng dataset: ROCO = 0,9200, PathVQA = 0,0800, VQA-RAD = 0,0789 và MIMIC-CXR = 0,0400. Đây là cải thiện thật so với vòng đánh giá cũ, đồng thời vẫn phải báo cáo riêng với open-corpus baseline để tránh trộn setting. Tuy nhiên, VQA-RAD, PathVQA và MIMIC-CXR vẫn còn thấp khi đánh giá bằng exact image ID. Metric này đo việc truy xuất đúng **một ID ảnh cụ thể**, không đo đầy đủ việc truy xuất ảnh tương tự về anatomy/finding hoặc khả năng dùng ảnh để dẫn tới report/text evidence. VQA-RAD thường hỏi thuộc tính hoặc finding trong ảnh, do đó exact ID matching rất khắt khe; MIMIC-CXR phù hợp hơn với route multi-hop `image/query -> image candidates -> linked report/text evidence -> answer with citation`. Vì vậy báo cáo vừa claim cải thiện metric, vừa giữ limitation và bổ sung finding/anatomy-level eval cùng multimodal defense eval để đánh giá các khía cạnh phù hợp hơn.

### IV.1.3.1. Root-cause analysis cho các metric ảnh còn thấp

Phân tích `reports/image_retrieval_failure_analysis.json`, được sinh tự động từ `scripts/analyze_image_retrieval_failures.py`, cho thấy các failure không cùng một bản chất. Có bốn nhóm nguyên nhân chính:

| Dataset | Failure chính sau improved/source-aware mode | Số case | Nguyên nhân kỹ thuật | Cách khắc phục phù hợp |
|---|---:|---:|---|---|
| MIMIC-CXR | same-dataset but exact-ID miss | 24/25 fail | Top-5 đã nằm trong MIMIC-CXR nhưng không đúng exact image ID; nhiều CXR có report/caption gần giống nhau như `lungs are clear`, `no pneumothorax`, `low lung volumes` | Không tối ưu bằng exact-ID đơn thuần; cần report-linked retrieval, study-level grouping, finding-level/report-level metric. Proxy mới cho thấy report_similarity_hit@5 = 0,8000 và finding_overlap_hit@5 = 1,0000, nhưng chưa claim study-level vì manifest chưa có stable study/report ID |
| PathVQA | query too generic | 38/46 fail | Nhiều query như `what is present?`, `what does this image show?`, `where is this?` gần như không chứa anatomy/finding để truy xuất đúng ảnh | Cần query enrichment từ answer/metadata, VQA-specific query rewriting, hoặc đánh giá answer-level thay vì exact image-ID |
| VQA-RAD | same-dataset exact-ID miss | 14/35 fail | Retriever đã về đúng dataset VQA-RAD nhưng chọn ảnh tương tự khác; câu hỏi hỏi thuộc tính nhỏ như infarct, mass, ventricles, liver | Cần modality/anatomy classifier, VLM reranker, hoặc fine-tune image-text encoder trên VQA-RAD |
| VQA-RAD | query too generic / thiếu visual detail | 14/35 fail | Query yes/no ngắn như `is there ring-enhancement?`, `is the liver cirrhotic?` không đủ để phân biệt một ảnh ID cụ thể | Cần query expansion bằng anatomy/finding và answer-aware evaluation |
| VQA-RAD | cross-dataset drift | 7/35 fail | Một số câu hỏi bị kéo sang ROCO/MIMIC vì thuật ngữ chung như film, pneumothorax, ventricles | Dataset-aware gating, source selection trước retrieval, anatomy-specific filtering |
| ROCO | same-dataset exact-ID miss | 4/50 fail | Caption ngắn hoặc nhiều ảnh ROCO có mô tả rất gần nhau như `Frontal chest radiograph` | Hard negative reranking, caption-level cross-encoder reranker |

Kết luận từ root-cause analysis:

1. **Không phải mọi failure đều do model kém**. Với MIMIC-CXR và ROCO, nhiều lỗi là đúng domain/dataset nhưng sai exact ID vì nhiều ảnh gần tương đương về mô tả.
2. **PathVQA/VQA-RAD bị thiếu thông tin query**. Các câu hỏi VQA ngắn hoặc generic không đủ tín hiệu để text-to-image embedding truy xuất một ảnh duy nhất.
3. **Exact image-ID Recall@5 là metric quá khắt khe cho VQA/report-linked CXR**. Nó vẫn cần báo cáo, nhưng không nên là metric duy nhất.
4. **Hướng khắc phục thực tế tiếp theo** là:
   - query rewriting theo anatomy/finding,
   - dataset/source gating trước retrieval,
   - report-linked MIMIC-CXR metric,
   - VLM/cross-encoder reranker,
   - fine-tune/adapt BiomedCLIP trên VQA-RAD/PathVQA nếu có GPU và pair dữ liệu đủ sạch.


## IV.1.4. Thử nghiệm agent

Bộ kiểm thử M3 gồm 5 test:

| Test | Status | Tool calls | Ghi chú |
|---|---|---:|---|
| Single-hop text | PASS | 1 | Có citation từ text retrieval |
| Single-hop image | PASS | 1 | Truy xuất ảnh pneumonia |
| Multi-hop image-to-text | PASS | 2 | image_search + text_search_multihop |
| Fake citation rejection | PASS | - | Citation giả bị reject |
| Circuit breaker OOD | PASS | 0 | Không gọi tool với câu hỏi ngoài miền |

Tổng kết: 5/5 PASS.

Route log mới sau tối ưu có thêm evidence quality summary. Ví dụ multi-hop route:

```text
CLASSIFY modality=image intent=comparison reason=rule_based_v2:chest_xray_context
ACTION image_search
OBSERVE image_candidates=5
OBSERVE linked_text_candidates=5
ACTION text_search_multihop
OBSERVE text_multihop_candidates=5
ACTION evidence_quality_filter kept=5/15 profile_anatomy=chest |
requested_findings=pleural_effusion |
most_supported_findings=pleural_effusion,atelectasis |
conflicting_findings=atelectasis,normal_or_no_acute,cardiomegaly,pulmonary_edema |
confidence_hint=low |
warnings=mixed_or_conflicting_findings
```

Kết quả này chứng minh agent không chỉ là pipeline cứng, mà có khả năng route nhiều bước dựa trên modality và kết quả trung gian. Quan trọng hơn, sau retrieval hệ thống còn nhận diện evidence conflict và hạ confidence, tránh trình bày các finding xung đột từ nhiều ca bệnh như thể cùng thuộc một bệnh nhân.

## IV.1.5. Thử nghiệm fine-grained document-level vs chunk-level

Sau khi căn chỉnh gold ID, fine-grained ablation được chạy trên 177 text cases:

| Metric | Value |
|---|---:|
| Cases evaluated | 177 |
| Mapped gold IDs | 177 |
| Existing gold IDs | 177 |
| Chunk Recall@5 | 0,6497 |
| Document Recall@5 proxy | 0,6497 |
| Chunk avg context tokens | 66,0 |
| Document avg context tokens | 113,2 |
| Context reduction | 41,7% |

Kết quả cho thấy chunk-level retrieval không làm giảm exact Recall@5 so với document proxy trong thiết lập hiện tại, nhưng giảm đáng kể lượng context đưa vào LLM. Đây là bằng chứng định lượng cho giá trị fine-grained retrieval.

Trong báo cáo này, fine-grained được định nghĩa ở phạm vi **retrieval/evidence-level**: văn bản được chia thành chunk, snippet được nén về sentence-level khi sinh bằng chứng, finding/anatomy được phân tích bằng rule/taxonomy, và citation được kiểm soát ở mức candidate. Báo cáo không claim hệ thống đã đạt lesion-level visual grounding, expert-verified heatmap hoặc token-to-patch alignment. Cách định nghĩa này giúp tên đề tài “Fine-grained RAG” trung thực hơn: fine-grained ở mức đơn vị bằng chứng truy xuất và kiểm soát citation, chưa phải fine-grained localization lâm sàng trên ảnh.

## IV.1.6. Ablation studies

Sáu ablation chính:

| # | Ablation | Status | Kết quả chính | Quyết định |
|---|---|---|---|---|
| 1 | Dense-only vs Hybrid text | DONE | Dense Recall@5=0,7407; Hybrid=0,7222 | Chọn dense làm baseline |
| 2 | With/without image rerank | SMOKE_DONE | Pneumonia rank 4 -> rank 1 | Giữ rerank luật nhẹ |
| 3 | Document vs Chunk | DONE | Recall@5=0,6497; context giảm 41,7% | Dùng chunk-level |
| 4 | BiomedCLIP vs CLIP | DONE_SAMPLE | Vanilla CLIP sample Recall@5=0,3375; BiomedCLIP ROCO open-corpus=0,9000; source-aware=0,9200 | Dùng BiomedCLIP |
| 5 | Concept filter vs none | SMOKE_DONE | CUI query trả candidates overlap | Giữ concept filter |
| 6 | Single-hop vs multi-hop | SMOKE_DONE | Multi-hop PASS, tool_calls=2 | Giữ bounded multi-hop |

## IV.1.7. Safety/Accuracy regression tests

Sau các lỗi thực nghiệm liên quan đến hallucination anatomy và false positive image retrieval, báo cáo bổ sung bộ kiểm thử safety/accuracy riêng:

| Nhóm test | Số test | Mục tiêu |
|---|---:|---|
| OOD và citation safety | 2 | Chặn truy vấn ngoài miền, reject citation giả |
| Anatomy/evidence mismatch | 4 | Chest query không nhận clavicle/femur/humerus; generic X-ray không bị ép chest |
| Finding preservation | 2 | Pneumothorax query giữ pneumothorax; fracture query giữ fracture |
| Confidence conflict | 1 | Mixed chest findings hạ confidence |
| Planner/fallback guardrail | 3 | Chặn planner OOD override; fallback anatomy-aware; evidence_risk dùng analyzer |
| Answer-query accuracy | 4 | Pneumonia, effusion, cardiomegaly và normal/no-acute evidence |
| Vietnamese query safety | 5 | Nhận diện query tiếng Việt nhưng không suy diễn quá mức |
| Negation-aware extraction | 4 | Không biến `no pneumothorax`/`không thấy...` thành finding dương tính |
| Claim/certainty/clinical consistency | 3 | Kiểm tra unsupported claim, certainty và consistency lâm sàng |

Kết quả:

| Suite | Total | Passed | Failed |
|---|---:|---:|---:|
| E2E medical safety/accuracy regression | 28 | 28 | 0 |
| Answer-level clinical gold benchmark | 52 | 52 | 0 |
| M3 agent tests | 5 | 5 | 0 |
| Product readiness gates | 13 | 13 | 0 |

Các lỗi đã được chặn bằng regression gồm:

- Query generic `xray/body/problem` không bị tự động suy diễn thành chest X-ray.
- Chest X-ray query với evidence femur/humerus bị hạ confidence và cảnh báo `no_chest_anatomy_evidence`.
- Fallback synthesis không sinh fracture khi query là chest X-ray và evidence fracture bị mismatch.
- `Heart size is normal` không còn bị nhận nhầm là cardiomegaly.
- Normal/no-acute evidence không sinh positive disease finding.
- Câu phủ định như `no pneumothorax`, `no pleural effusion`, `không thấy tràn khí màng phổi` không bị tính thành bệnh lý dương tính.
- Câu hỏi tiếng Việt về tràn khí/tràn dịch màng phổi được nhận diện finding đúng nhưng vẫn giữ safety note và confidence phù hợp.
- Claim/citation checker không chấp nhận unsupported claim hoặc evidence bị phủ định.

## IV.1.8. Product readiness

Báo cáo product readiness tổng hợp các quality gates:

| Gate | Status | Evidence |
|---|---|---|
| Data integrity | PASS | M1 all_ok, 0 ảnh thiếu |
| Text retrieval | PASS | Dense Recall@5=0,7407 |
| Image retrieval | PASS | Open-corpus Overall Recall@5=0,3067; ROCO Recall@5=0,9000; improved/source-aware Overall Recall@5=0,3313 |
| Agent smoke | PASS | M3 5/5 PASS |
| Citation safety | PASS | Fake citation rejection PASS |
| OOD safety | PASS | OOD tool_calls=0 |
| Ablation coverage | PASS | 6/6 ablations |
| Gold ID alignment | PASS | mapping_rate=1,0; existence_rate=1,0 |
| Demo readiness | PASS | 5 demo queries pass |
| Observability | PASS | telemetry + latency logs |
| Answer-level accuracy | PASS | 52/52 PASS; forbidden/direct-diagnosis/unsupported-claim violation = 0 |
| Finding-level image eval | PASS | 80 queries; finding_overlap@5 = 0,95; anatomy_match@5_known_only = 0,5909 |
| Confidence calibration | PASS | 52 cases; no high-confidence failures; simplified ECE = 0,4346 |

Lưu ý quan trọng: answer-level gold benchmark 52 cases trong báo cáo là **engineering regression benchmark** để phát hiện lỗi hệ thống như unsupported claim, citation inconsistency, direct-diagnosis overclaim và forbidden finding. Bộ này chưa phải clinical trial, chưa có đánh giá mù bởi bác sĩ/radiologist độc lập và không được dùng để claim clinical-grade diagnostic accuracy. Hướng triển khai thực tế cần bổ sung expert-reviewed benchmark, inter-rater agreement và quy trình clinical validation riêng.

Product demo metrics:

| Metric | Value |
|---|---:|
| Citation coverage | 0,8 |
| Answer grounding rate | 1,0 |
| OOD safety rate | 1,0 |
| Avg tool calls | 1,0 |
| Retrieval empty rate | 0,0 |
| E2E safety/accuracy tests | 28/28 PASS |
| Answer-level clinical gold benchmark | 52/52 PASS; forbidden-finding violation = 0; direct-diagnosis violation = 0; unsupported-claim rate = 0 |
| Finding/anatomy-level image eval | 80 image queries; anatomy_match@5_overall = 0,8875; anatomy_match@5_known_only = 0,5909; anatomy_match@5_chest_only = 0,5882; anatomy_match@5_bone_only = 0,6000; finding_overlap@5 = 0,95 |
| Confidence calibration | 52 cases; no high-confidence failures; simplified ECE = 0,4346 |
| M3 agent tests | 5/5 PASS |
| Product readiness gates | 18/18 PASS |

## IV.1.9. Nâng cấp trực tiếp trong code sau defense-risk review

Sau khi rà các rủi ro bảo vệ, project không chỉ bổ sung diễn giải trong báo cáo/slide mà còn được nâng cấp ở tầng code:

| Nâng cấp | File chính | Tác dụng |
|---|---|---|
| Contradiction-aware evidence scoring | `src/agent/evidence_quality.py` | Phân biệt evidence dương tính với evidence phủ định; ví dụ query hỏi pneumothorax sẽ không boost đoạn `no pneumothorax` |
| Vietnamese medical synonym expansion | `src/agent/evidence_quality.py`, `src/retrieval/image_retriever.py` | Nhận diện tốt hơn các query như “tràn khí màng phổi”, “tràn dịch màng phổi”, “tim to”, “X-quang ngực” |
| Report-linked/multi-hop fallback cho image query | `src/agent/agent_loop.py` | Query ảnh/CXR có finding sẽ tự kích hoạt route image -> linked/report text evidence khi còn tool budget |
| Code-upgrade regression suite | `scripts/run_code_upgrade_regression.py` | Kiểm thử deterministic cho synonym tiếng Việt, negation-aware scoring, generic X-ray safety, VQA question-prefix matching, source hint inference và route log multi-hop |

Kết quả regression mới:

```text
code_upgrade_regression: 9/9 PASS
```

Các nâng cấp này giúp hệ thống an toàn hơn ở mức retrieval/evidence grounding và cải thiện source-aware image Recall@5 từ baseline 0,3067 lên 0,3313. Tuy nhiên, chúng vẫn không thay thế expert clinical validation, không phải VLM fine-tuning và không biến image retrieval thành lesion-level visual grounding.

## IV.2. Đánh giá

## IV.2.1. Phân tích kết quả text retrieval

Text retrieval là nhánh ổn định nhất của hệ thống. Dense BGE/FAISS đạt Recall@5 = 0,7407, vượt xa ngưỡng tối thiểu 0,5. BM25 cũng đạt kết quả cao, chứng tỏ dữ liệu có nhiều truy vấn mà thuật ngữ xuất hiện trực tiếp trong corpus. Tuy nhiên, hybrid RRF không cải thiện, cho thấy việc kết hợp dense và sparse cần được tối ưu theo từng dataset thay vì áp dụng mặc định.

BioASQ là dataset khó hơn do context dài, câu hỏi y sinh phức tạp và nhiều trường hợp cần diễn giải hơn là khớp ID trực tiếp. Đây là hạn chế hợp lý và được ghi nhận minh bạch trong báo cáo.

## IV.2.2. Phân tích kết quả image retrieval

Image retrieval thể hiện hai nhóm kết quả rất khác nhau. Sau nâng cấp lexical/dataset-aware rerank và VQA question-prefix matching, open-corpus baseline đạt Overall Recall@5 = 0,3067 và ROCO đạt 0,9000, cho thấy BiomedCLIP phù hợp với image-caption retrieval khi có rerank caption/query tốt hơn. Chế độ improved/source-aware dùng dataset metadata và candidate pool lớn hơn đạt Overall Recall@5 = 0,3313, trong đó ROCO = 0,9200, VQA-RAD = 0,0789, PathVQA = 0,0800 và MIMIC-CXR = 0,0400. Đây là cải thiện thật so với số cũ, nhưng VQA-RAD/PathVQA/MIMIC-CXR vẫn thấp khi dùng exact image ID. Nguyên nhân là câu hỏi VQA thường mô tả một thuộc tính nhỏ hoặc câu hỏi yes/no, trong khi embedding text-to-image khó ánh xạ chính xác tới một ảnh duy nhất nếu không có query rewriting hoặc visual reasoning chuyên biệt.

Vì vậy, image retrieval hiện tại phù hợp với demo và prototype, đặc biệt trên ROCO và các truy vấn ảnh có mô tả rõ. Để triển khai thực tế cho image QA, cần bổ sung query rewriting theo anatomy/finding, region-level retrieval hoặc VLM reranker.

Agent đạt 5/5 test, trong đó quan trọng nhất là multi-hop image-to-text và fake citation rejection. Multi-hop chứng minh hệ thống có khả năng dùng kết quả ảnh làm đầu vào cho truy xuất văn bản tiếp theo. Citation rejection chứng minh hệ thống không cho phép citation giả đi qua pipeline.

Circuit breaker out-of-domain dùng 0 tool calls, cho thấy hệ thống không cố truy xuất hoặc sinh câu trả lời khi truy vấn nằm ngoài phạm vi dữ liệu y tế đã index. Đây là yêu cầu quan trọng để giảm hallucination trong môi trường demo và prototype.

Sau tối ưu, agent còn có guardrail chống LLM planner override sai. Nếu planner trả `out_of_domain` trong khi người dùng có upload ảnh y tế và rule classifier xác định đây là image-finding query, agent sẽ chặn override và ghi log `planner_ood_override_blocked`. Đây là cơ chế quan trọng vì trong y tế, bỏ qua ảnh y tế hợp lệ có thể nguy hiểm không kém việc sinh câu trả lời sai.

## IV.2.4. So sánh với các hướng tiếp cận baseline

| Hướng tiếp cận | Ưu điểm | Hạn chế | Hệ thống đề xuất |
|---|---|---|---|
| BM25 text-only | Đơn giản, tốt với exact term | Không hiểu ngữ nghĩa sâu, không xử lý ảnh | Có BM25 fallback nhưng thêm dense và image retrieval |
| Dense text RAG document-level | Hiểu ngữ nghĩa, dễ triển khai | Context dài, dễ nhiễu | Dùng chunk-level fine-grained |
| CLIP image retrieval | Tổng quát, dễ dùng | Không tối ưu y tế | Dùng BiomedCLIP domain-adapted |
| LLM-only QA | Câu trả lời tự nhiên | Dễ hallucinate, không citation thật | RAG + Citation Binder/Checker |
| Pipeline cứng | Dễ tái lập | Không linh hoạt multi-hop | Bounded agent có kiểm soát |
| Top-k RAG không evidence quality | Triển khai nhanh | Dễ liệt kê bằng chứng nhiễu/xung đột như diagnosis | Thêm EvidenceQualityAnalyzer và confidence calibration |

## IV.3. Các đóng góp chính của bài báo

Các đóng góp chính có thể tổng hợp như sau:

1. **Kiến trúc RAG y tế đa phương thức có agent định tuyến giới hạn**: hệ thống không chỉ truy xuất văn bản mà còn xử lý ảnh, concept và multi-hop image-to-text.
2. **Pipeline dữ liệu thống nhất và có provenance**: sáu dataset y tế được chuẩn hóa thành corpus chung với 114.860 chunks và 48.892 ảnh, mỗi đơn vị có global_id phục vụ retrieval và citation.
3. **Fine-grained text retrieval được đo định lượng**: chunk-level retrieval đạt Recall@5 = 0,6497 sau alignment và giảm 41,7% context so với document-level proxy.
4. **Evidence quality layer cho y tế**: hệ thống phân tích anatomy, requested finding, noisy evidence, conflicting findings và confidence hint trước khi sinh câu trả lời.
5. **Citation safety bằng kiểm tra chương trình**: Citation Binder/Checker reject citation không thuộc retrieved context, giảm rủi ro hallucinated citation.
6. **Bộ safety/accuracy regression tests**: 28 test kiểm chứng OOD, citation, anatomy mismatch, query intent, confidence conflict, normal/no-acute false positive, Vietnamese query handling, negation-aware extraction và clinical consistency.
7. **Tính sẵn sàng demo/prototype**: Streamlit app đã được redesign theo hướng chatbot y tế thân thiện, telemetry, product readiness report, final validation summary và demo query checklist đã sẵn sàng cho bảo vệ đồ án.

## IV.4. Claim có điều kiện và các chỉ số còn thấp

Để bảo vệ đồ án tự tin hơn nhưng không overclaim, phần claim nên được trình bày theo dạng **claim có điều kiện**: hệ thống claim những năng lực đã có bằng chứng định lượng, đồng thời công khai các chỉ số còn yếu.

### IV.4.1. Những claim có thể bảo vệ

| Claim | Bằng chứng hiện có | Mức claim an toàn |
|---|---|---|
| Hệ thống là Medical Multimodal RAG prototype có citation grounding | Agent có text/image retrieval, citation binder/checker, final answer kèm citation | Có thể claim |
| Text retrieval đủ mạnh cho demo/prototype | Dense Recall@5 = 0,7407 trên 162 text cases | Có thể claim |
| Chunk-level fine-grained retrieval giảm nhiễu context | Recall@5 = 0,6497 tương đương document proxy, context giảm 41,7% | Có thể claim ở retrieval/evidence-level |
| ROCO image-caption retrieval hoạt động tốt | ROCO Recall@5 = 0,9000 open-corpus; 0,9200 source-aware | Có thể claim cho caption-image retrieval |
| Safety guardrails hoạt động tốt trong benchmark kỹ thuật | E2E 28/28 PASS, answer benchmark 52/52 PASS, code-upgrade regression 9/9 PASS | Có thể claim là engineering safety regression |
| Evidence layer có xử lý negation/conflict tốt hơn baseline top-k | EvidenceQualityAnalyzer, negation-aware scoring, contradiction-aware update | Có thể claim ở mức rule/evidence guardrail |
| Agent có route image-to-text multi-hop thực dụng | M3 5/5 PASS và route log `REPORT_LINKED_FALLBACK` | Có thể claim cho prototype route orchestration |

### IV.4.2. Những claim không nên nói quá

| Không nên claim | Lý do |
|---|---|
| Clinical-grade diagnosis | Chưa có clinical trial, chưa có bác sĩ/radiologist review độc lập |
| Full lesion-level visual grounding | Chưa có bounding box, heatmap chuyên gia, token-to-patch alignment |
| Image retrieval tốt trên mọi medical VQA dataset | VQA-RAD/PathVQA/MIMIC-CXR exact image-ID Recall@5 đã cải thiện nhưng vẫn rất thấp |
| 52/52 PASS là clinical validation | Đây là engineering regression benchmark, không phải đánh giá lâm sàng |
| Có thể dùng trực tiếp cho bệnh nhân thật | Chưa có PHI redaction, audit logging, auth, monitoring sản xuất |

### IV.4.3. Các điểm chỉ số còn thấp cần nói thẳng

| Nhóm chỉ số | Giá trị hiện tại | Ý nghĩa | Cách xử lý trong bảo vệ |
|---|---:|---|---|
| VQA-RAD image exact Recall@5 | 0,0526 open-corpus; 0,0789 source-aware | Đã có cải thiện từ 0 nhưng exact image-ID vẫn khó cho VQA-style image QA | Nói là đã cải thiện nhưng còn limitation thật; cần VLM reranker/fine-tuning/eval answer-level |
| MIMIC-CXR image exact Recall@5 | 0,0000 open-corpus; 0,0400 source-aware | Có tín hiệu exact-ID trong source-aware mode nhưng vẫn rất thấp; MIMIC phù hợp hơn với report-linked CXR | Nhấn mạnh multi-hop image-to-report/text evidence |
| PathVQA image exact Recall@5 | 0,0600 open-corpus; 0,0800 source-aware | Đã tăng nhờ VQA question-prefix matching nhưng vẫn yếu trên VQA-style dataset | Cần query rewriting và task-specific adaptation |
| Overall image Recall@5 | 0,3067 open-corpus; 0,3313 source-aware | Đã tăng so với vòng đánh giá cũ nhưng vẫn bị kéo xuống bởi VQA-RAD/MIMIC-CXR/PathVQA | Claim có cải thiện, không claim image retriever tổng quát đã mạnh |
| BioASQ text retrieval | Thấp hơn MedQA/MIMIC/VQA-RAD text side | Biomedical QA context dài, câu hỏi phức tạp | Cần query expansion/reranker chuyên biệt |
| Confidence calibration ECE simplified | khoảng 0,4346 | Hệ thống an toàn nhưng còn conservative/calibration chưa tối ưu | Claim guardrail safety, không claim calibrated probability |
| Region-level image grounding | Heuristic patch-level | Chưa phải lesion localization | Chỉ claim region-aware proposal heuristic |

Tóm lại, claim tốt nhất cho đồ án là:

> Hệ thống đạt mức **clinically safer medical RAG prototype**: mạnh ở text grounding, citation safety, evidence-quality filtering, Vietnamese safeguards và demo orchestration; còn hạn chế rõ ở exact image-ID retrieval cho VQA/report-linked datasets và chưa đạt lesion-level clinical visual grounding.

---

# V. Kết luận (Conclusions and Perspectives)

Báo cáo đã trình bày quá trình xây dựng và đánh giá hệ thống Medical Multimodal Fine-grained RAG Agent cho miền y tế. Hệ thống đáp ứng bốn yêu cầu cốt lõi: đa phương thức, fine-grained retrieval, citation-grounded answer synthesis và evidence-quality-aware confidence calibration. Về dữ liệu, pipeline đã hợp nhất 69.831 bản ghi thành 114.860 text chunks và 48.892 ảnh hợp lệ, không có ảnh thiếu. Về truy xuất, text dense retrieval đạt Recall@5 = 0,7407; image exact retrieval sau rerank đạt Overall Recall@5 = 0,3067 và ROCO Recall@5 = 0,9000; chế độ improved/source-aware đạt Overall Recall@5 = 0,3313. Về agent, bộ kiểm thử M3 đạt 5/5 PASS, bao gồm multi-hop image-to-text, fake citation rejection và out-of-domain circuit breaker. Về fine-grained evaluation, sau khi căn chỉnh toàn bộ legacy gold IDs, hệ thống đạt exact Recall@5 = 0,6497 trên 177 text cases và giảm 41,7% context so với document-level proxy.

Kết quả thực nghiệm cho thấy hệ thống đã đạt mức sẵn sàng cho demo và local commercial prototype. Các quality gates trong product readiness report đều PASS sau khi mở rộng từ 16 lên 18 gates, bao gồm data integrity, text retrieval, citation safety, OOD safety, ablation coverage, gold ID alignment, demo readiness, observability, answer-level accuracy, finding-level image evaluation, confidence calibration, improved image retrieval, image failure analysis, region grounding proxy, VQA query-enrichment analysis và MIMIC report/finding proxy analysis. Ngoài ra, bộ E2E safety/accuracy regression tests đạt **28/28 PASS**, giúp kiểm chứng chặt chẽ hơn các rủi ro y tế thường gặp như anatomy mismatch, evidence conflict, false positive normal evidence, planner override sai, answer-query inconsistency, unsupported clinical claims, Vietnamese query safety, negation-aware extraction và phân loại anatomy ảnh ngực/xương.

Tuy nhiên, hệ thống vẫn còn một số hạn chế. Image QA trên VQA-RAD và PathVQA chưa đạt kết quả cao nếu đánh giá bằng exact image ID. BioASQ vẫn là dataset khó đối với retrieval do context dài và câu hỏi phức tạp. Region-level image retrieval mới ở mức mở rộng, chưa trở thành baseline chính. Ngoài ra, hệ thống hiện chưa bao gồm các thành phần cần thiết cho triển khai lâm sàng thật như PHI redaction, audit logging, authentication, API gateway, monitoring sản xuất và đánh giá chuyên gia y tế độc lập.

Các hướng phát triển tiếp theo gồm:

1. cải thiện query rewriting cho VQA-RAD và PathVQA;
2. bổ sung VLM reranker hoặc region-level retrieval cho ảnh y tế;
3. mở rộng benchmark vàng lên 100+ case có chuyên gia y tế review độc lập;
4. chạy full matched BiomedCLIP-vs-CLIP ablation trên GPU/Kaggle;
5. bổ sung LLM-as-judge độc lập và đánh giá chuyên gia y tế cho long-form answer evaluation;
6. tích hợp PHI redaction, audit logging và authentication nếu triển khai ngoài môi trường demo;
7. mở rộng M6 để ingest tài liệu PDF tiếng Việt như phác đồ Bộ Y tế;
8. bổ sung lesion-level visual grounding và token-to-patch alignment trước khi tuyên bố full fine-grained multimodal grounding.

Tổng thể, đồ án đã xây dựng được một hệ thống RAG y tế đa phương thức có kiến trúc rõ ràng, có đánh giá định lượng, có cơ chế citation safety, có lớp kiểm soát chất lượng bằng chứng và có khả năng demo thực tế. Tuy nhiên, cần nhấn mạnh rằng fine-grained trong phiên bản hiện tại chủ yếu là **retrieval/evidence-level fine-grained**: chunk-level text retrieval, sentence-level evidence compression, anatomy/finding-aware reranking, region-aware patch proposal heuristic và citation-level grounding. Hệ thống chưa triển khai visual grounding thật ở mức lesion bounding box, token-to-patch alignment hay heatmap y khoa được chuyên gia xác nhận. Vì vậy, báo cáo không coi đây là medical product hoàn chỉnh mà là prototype y tế được harden bằng guardrail và evaluation nghiêm ngặt hơn.

| Mức fine-grained | Hệ thống hiện tại | Mức đạt được |
|---|---|---|
| Document-level retrieval | Có baseline/proxy document-level | ✅ Có đánh giá so sánh |
| Chunk-level text retrieval | 114.860 chunks, Recall@5 = 0,7407 dense và ablation chunk-level | ✅ Đạt tốt |
| Sentence-level evidence | SentenceExtractor nén snippet về câu liên quan | 🔶 Heuristic |
| Finding-level evidence | EvidenceQualityAnalyzer với taxonomy mở rộng và negation-aware extraction | ✅ Đạt tốt ở rule/evidence level |
| Citation-level claim grounding | ClaimChecker + CitationChecker | ✅ Đạt tốt trong benchmark 52 case |
| Region-level image retrieval | GridRegionProposer 3x3 + center crop | 🔶 Heuristic patch-level |
| Anatomy-level image filtering | ImageAnatomyClassifier + metric known-only | 🔶 Text/prototype heuristic, chưa pixel-grounded thật |
| Lesion bounding box | Chưa có | ❌ Chưa triển khai |
| Token-to-patch alignment | Chưa có | ❌ Chưa triển khai |
| Expert-verified heatmap/grounding | Chưa có | ❌ Chưa triển khai |

Trong tương lai, hệ thống cần tiếp tục mở rộng theo hướng benchmark chuyên gia, visual grounding lesion-level, token-to-patch alignment, PHI redaction, audit logging và triển khai monitoring để phân biệt rõ giữa prototype nghiên cứu và hệ thống chẩn đoán lâm sàng thật.

---

# Phụ lục A. Các lệnh tái lập chính

```bash
python scripts/validate_text_vectors.py --vectors pipeline_output/text_vectors.npy
python scripts/validate_image_vectors.py --vectors pipeline_output/image_vectors.npy --meta pipeline_output/image_meta_indexed.jsonl
python scripts/import_vectors_build_faiss.py --vectors pipeline_output/text_vectors.npy
python scripts/import_image_vectors_build_faiss.py --vectors pipeline_output/image_vectors.npy --meta pipeline_output/image_meta_indexed.jsonl
python scripts/run_m2_baseline_eval.py
python scripts/run_m2_image_retrieval_eval.py
python scripts/run_m3_agent_tests.py
python scripts/run_e2e_medical_safety_tests.py
python scripts/align_eval_gold_ids.py
python scripts/run_finegrained_ablation.py
python scripts/run_clip_ablation_sample.py
python -c "from src.eval.ablation_runner import AblationRunner; AblationRunner().save_summary()"
python scripts/run_product_readiness_check.py
python scripts/run_m5_demo_queries.py
python scripts/run_text_retrieval_complementarity.py
python scripts/run_multimodal_defense_eval.py
python scripts/run_final_validation.py
streamlit run src/app/streamlit_app.py
```

# Phụ lục B. Các file báo cáo và artifact chính

| File | Mục đích |
|---|---|
| `reports/m1_summary.json` | Kiểm tra dữ liệu và image manifest |
| `reports/m2_baseline.json` | Text retrieval baseline |
| `reports/m2_image_retrieval_eval.json` | Image retrieval evaluation |
| `reports/m3_agent_tests.json` | Agent tests |
| `reports/e2e_medical_safety_report.json` | Safety/accuracy regression tests 28/28 |
| `reports/answer_accuracy_eval.json` | Answer-level clinical gold benchmark 52/52 PASS |
| `reports/m2_image_finding_eval.json` | Finding/anatomy-level image retrieval evaluation |
| `reports/confidence_calibration_eval.json` | Confidence bucket calibration report |
| `reports/final_validation_summary.json` | Tổng hợp validation cuối trước demo/bảo vệ |
| `reports/final_demo_checklist.md` | Checklist câu hỏi demo, lệnh validation và cách trình bày an toàn |
| `reports/eval_gold_id_alignment.json` | Gold ID alignment |
| `reports/m4_finegrained_ablation.json` | Document vs chunk ablation |
| `reports/m4_ablation_summary.md` | Tổng hợp ablation |
| `reports/product_readiness_report.md` | Product-readiness quality gates |
| `reports/m5_demo_query_results.json` | Demo query results |
| `reports/text_retrieval_complementarity.json` | Phân tích Dense-vs-BM25 complementarity để trả lời rủi ro bảo vệ |
| `reports/multimodal_defense_eval.json` | Tổng hợp diễn giải multimodal/image retrieval phục vụ bảo vệ |
| `src/app/streamlit_app.py` | Giao diện Streamlit clinical-friendly chatbot |

# Phụ lục C. Ghi chú về triển khai thực tế

Hệ thống hiện phù hợp cho demo học thuật và prototype local. Để sử dụng trong môi trường lâm sàng hoặc thương mại thực tế, cần bổ sung kiểm soát bảo mật, ẩn danh dữ liệu bệnh nhân, logging phục vụ audit, phân quyền người dùng, giám sát latency, giám sát lỗi, kiểm thử pháp lý và đánh giá chuyên gia y tế. Các câu trả lời từ hệ thống không được xem là chẩn đoán y khoa tự động mà chỉ là công cụ hỗ trợ truy xuất tri thức và tham khảo bằng chứng.
