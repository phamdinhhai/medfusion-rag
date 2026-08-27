# Kaggle Image Embedding Runbook

Bạn đúng: hiện tại mới chạy `kaggle_text_embedding.py`; `kaggle_image_embedding.py` chưa chạy.

---

## Khi nào chạy image embedding?

Có 2 lựa chọn:

### Option A — Chạy ngay song song nếu còn Kaggle GPU/session
- Ưu điểm: tiết kiệm thời gian tổng.
- Nhược điểm: cần upload/mount toàn bộ image folders lên Kaggle đúng path.

### Option B — Chờ text embedding xong rồi chạy image embedding
- Ưu điểm: kiểm soát lỗi từng bước, ít rủi ro quota/session.
- Nhược điểm: tổng thời gian dài hơn.

**Khuyến nghị:** Nếu Kaggle còn session/GPU và dataset ảnh đã sẵn, chạy image embedding ngay sau text hoặc ở notebook/session riêng.

---

## Notice quan trọng về path ảnh

> [!IMPORTANT]
> `image_manifest.jsonl` hiện chứa Windows absolute paths như:
>
> `D:\Documents\Project\KS_Project_2\data\vqa_rad\images\train\train_0.jpg`
>
> Kaggle không đọc được path này nếu không remap.

Tôi đã vá `notebooks/kaggle_image_embedding.py` để tự remap sang:

```text
/kaggle/input/ks-project-2-data/data/<dataset-relative-path>
```

Mặc định script dùng:

```python
KAGGLE_IMAGE_ROOT = "/kaggle/input/ks-project-2-data/data"
```

Nếu Kaggle Dataset của bạn có root khác, set env trước khi chạy notebook:

```python
import os
os.environ["KAGGLE_IMAGE_ROOT"] = "/kaggle/input/YOUR_DATASET_NAME/data"
```

---

## Input cần có trên Kaggle

### Required
- `image_manifest.jsonl`
- Toàn bộ image folders:
  - `vqa_rad/images/...`
  - `pathvqa/images/...`
  - `roco/hf_subset_2_5gb/images/...`
  - `mimic_cxr/images/...`

Expected Kaggle layout nếu dùng default script:

```text
/kaggle/input/ks-project-2-data/data/
├── vqa_rad/images/...
├── pathvqa/images/...
├── roco/hf_subset_2_5gb/images/...
└── mimic_cxr/images/...
```

Manifest path expected:

```text
/kaggle/input/ks-project-2-corpus/image_manifest.jsonl
```

Nếu manifest nằm ở dataset khác, sửa dòng:

```python
MANIFEST_PATH = "/kaggle/input/ks-project-2-corpus/image_manifest.jsonl"
```

---

## Output từ Kaggle image embedding

Script sẽ tạo:

```text
/kaggle/working/image_vectors.npy
/kaggle/working/image_meta_indexed.jsonl
/kaggle/working/img_checkpoints/
```

Download về local:

```text
image_vectors.npy
image_meta_indexed.jsonl
```

---

## Import về local sau khi download

Trước khi build FAISS, validate vector/meta:

```bash
python scripts/validate_image_vectors.py \
  --vectors path/to/image_vectors.npy \
  --meta path/to/image_meta_indexed.jsonl
```

Nếu validation PASS, chạy import:

```bash
python scripts/import_image_vectors_build_faiss.py \
  --vectors path/to/image_vectors.npy \
  --meta path/to/image_meta_indexed.jsonl
```

Expected output:

```text
pipeline_output/indexes/image_faiss.index
pipeline_output/indexes/image_meta.jsonl
```

---

## Checklist trước khi chạy image notebook

- [ ] Kaggle GPU bật T4.
- [ ] Dataset chứa `image_manifest.jsonl` đã attach.
- [ ] Dataset chứa image folders đã attach.
- [ ] Kiểm tra path root ảnh trên Kaggle.
- [ ] Nếu root khác default, set `KAGGLE_IMAGE_ROOT`.
- [ ] Run notebook.
- [ ] Check 10 error đầu tiên nếu có lỗi path.
- [ ] Download `image_vectors.npy` và `image_meta_indexed.jsonl`.
- [ ] Import local bằng `scripts/import_image_vectors_build_faiss.py`.

---

## Notice quota/runtime

> [!WARNING]
> Image embedding nặng hơn text embedding. Với ~48,892 ảnh, thời gian dự kiến T4 khoảng 30–60 phút tùy I/O và batch size.

> [!TIP]
> Nếu bị OOM, giảm `BATCH_SIZE` trong notebook từ `32` xuống `16`.

> [!TIP]
> Nếu lỗi toàn bộ ảnh, gần như chắc chắn là sai `KAGGLE_IMAGE_ROOT` hoặc image dataset chưa attach đúng layout.

---

## Update hiện tại

Đã cập nhật `notebooks/kaggle_image_embedding.py` để dễ chạy hơn trên Kaggle:

- `KAGGLE_IMAGE_MANIFEST_PATH`: override path manifest nếu dataset mount khác tên.
- `KAGGLE_IMAGE_ROOT`: override root chứa folders ảnh.
- `KAGGLE_OUTPUT_DIR`: override output dir nếu cần.
- `KAGGLE_IMAGE_BATCH_SIZE`: giảm batch khi OOM, ví dụ `16`.
- `KAGGLE_IMAGE_CHECKPOINT_EVERY`: chỉnh tần suất checkpoint.
- `image_embedding_errors.jsonl`: tự lưu lỗi load ảnh nếu có.

Ví dụ cell cấu hình nên đặt **trước khi chạy script** trên Kaggle:

```python
import os
os.environ["KAGGLE_IMAGE_MANIFEST_PATH"] = "/kaggle/input/ks-project-2-corpus/image_manifest.jsonl"
os.environ["KAGGLE_IMAGE_ROOT"] = "/kaggle/input/ks-project-2-data/data"
os.environ["KAGGLE_IMAGE_BATCH_SIZE"] = "32"  # đổi thành 16 nếu OOM
```

Script sẽ in ra:

```text
Manifest path: ...
Image root: ...
Output dir: ...
Batch size: ...
```

> [!IMPORTANT]
> Nếu số `errors` lớn hoặc có `image_embedding_errors.jsonl`, kiểm tra ngay 10 dòng lỗi đầu.
> Không build image FAISS cho tới khi vector/meta validation PASS.
