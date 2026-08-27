# M2 Indexing Workflow — GPU/CPU Guide

## Vấn đề
CPU RTX-less hoặc laptop với 4GB VRAM không đủ để encode 114K chunks trong thời gian hợp lý:
- CPU (BAAI/bge-base): ~35s/batch × 3590 batches ≈ 35 giờ
- GPU T4 (Kaggle): ~2s/batch × 900 batches ≈ 30 phút

## Chiến lược: Kaggle→Local Pipeline

### Bước 1: Upload dữ liệu lên Kaggle
```
Kaggle > Datasets > New Dataset > Upload file:
  - pipeline_output/unified_corpus.jsonl (~159MB)   ← text chunks
  - pipeline_output/image_manifest.jsonl (~39MB)    ← image paths
  
(Với ảnh: hoặc mount datasets sẵn có trên Kaggle, hoặc upload dưới dạng zip)
```

### Bước 2: Chạy Text Embedding trên Kaggle T4
```python
# notebooks/kaggle_text_embedding.py
# 1. Tạo Notebook mới trên Kaggle, chọn GPU T4 x2
# 2. Upload unified_corpus.jsonl làm Input Dataset
# 3. Paste / upload script
# 4. Run → output: text_vectors.npy (~350MB cho 114K×768)
# 5. Download text_vectors.npy
```
Ước tính thời gian T4: ~15-20 phút.

### Bước 3: Import vectors về local + build FAISS index
```bash
python scripts/import_vectors_build_faiss.py \
    --vectors path/to/downloaded/text_vectors.npy
```
Output:
- `pipeline_output/indexes/text_faiss.index`
- `pipeline_output/indexes/text_meta.jsonl`

### Bước 4: Chạy Image Embedding trên Kaggle T4
```python
# notebooks/kaggle_image_embedding.py
# Cần mount image folders (vqa_rad, pathvqa, roco, mimic_cxr)
# Output: image_vectors.npy + image_meta_indexed.jsonl
```
Ước tính thời gian T4: ~30-45 phút (48K images × BiomedCLIP).

### Bước 5: Import image vectors
```bash
python scripts/import_vectors_build_faiss.py \
    --vectors path/to/image_vectors.npy \
    --corpus pipeline_output/image_manifest.jsonl
# (Cần tạo variant hoặc script riêng cho image FAISS)
```

### Bước 6: (Optional) Upsert vào Qdrant
```bash
# Start Qdrant Docker:
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant

# Create collections:
python scripts/create_qdrant_collections.py

# Index:
python scripts/run_m2_text_index.py  # (có cả Qdrant upsert logic)
```

## BM25 Index (Instant, không cần GPU)

BM25 đã được build và sẵn sàng ngay:
```bash
python scripts/run_m2_bm25_quick.py    # build BM25 (8.7s)
python scripts/run_m2_bm25_eval.py     # eval baseline (5 phút)
```

## Baseline Results (BM25-only, corrected ID mapping)

| Dataset | Recall@5 | Precision@5 | MRR |
|---|---:|---:|---:|
| medqa | 1.0000 | 0.2000 | 1.0000 |
| bioasq | 0.1200 | 0.0240 | 0.0373 |
| vqa_rad | 1.0000 | 0.2000 | 0.9347 |
| mimic_cxr | 1.0000 | 0.2000 | 0.9800 |
| **Overall** | **0.7284** | **0.1457** | **0.6849** |

Note: BM25 yếu trên bioasq vì context đã được tách ra khỏi query text (ngắn hơn) và cần semantic retrieval.
Dense BGE embedding + hybrid RRF dự kiến sẽ cải thiện nhóm BioASQ.

## File Summary

| File | Mục đích |
|---|---|
| `pipeline_output/unified_corpus.jsonl` | 114,860 fine-grained text chunks |
| `pipeline_output/image_manifest.jsonl` | 48,892 image records |
| `pipeline_output/indexes/bm25.pkl` | BM25 index |
| `pipeline_output/indexes/bm25_meta.jsonl` | BM25 metadata |
| `pipeline_output/indexes/text_faiss.index` | Dense text FAISS (sau Kaggle) |
| `pipeline_output/indexes/text_meta.jsonl` | Dense text metadata |
| `reports/m2_bm25_baseline.json` | BM25 eval report |
