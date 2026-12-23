# Báo cáo công việc: Lập chỉ mục và tìm kiếm FAISS

## Thông tin thành viên

- **Họ và tên:** Lê Duy Khánh
- **MSSV:** `2351160532`
- **Đề tài:** Hệ thống CBIR đa đặc trưng và phản hồi tương tác
- **Phạm vi phụ trách:** `core/indexing/indexer.py`, `scripts/build_index.py`, `tests/test_faiss_indexing.py`, `tests/test_khanh_indexing.py`.
- **Nhánh làm việc:** `khanh-65httt` (Đợt 1), `feat/v2-late-fusion-ann` (Đợt 2 & hoàn thiện lõi Đợt 3).

## 1. Tổng hợp hạng mục đã hoàn thành

### Đợt 1 (`v1.0`) — Hoàn thành
- `FaissIndexer` với `IndexFlatIP` (Cosine Similarity trên vector L2-normalized), `build_index`, `save_index`, `load_index`, `search`, `get_vector_by_id`, `get_total_images`.
- Script offline `scripts/build_index.py` quét đệ quy JPG/JPEG/PNG, bỏ qua ảnh lỗi `CBIRError`, sinh `cbir.faiss` và `metadata.pkl`.
- Chế độ dự phòng 6 ảnh mẫu (`data/sample_images/`) khi chưa có file `.faiss` để `app.py` và kiểm thử UI (`tests/test_ui_ac03.py`) chạy ổn định ngay khi clone mới.

### Đợt 2 (`v2.0` - Phần 1) — Hoàn thành
- **HNSW (`IndexHNSWFlat`):** tham số `index_type="hnsw"`, `hnsw_m`, `ef_search`, `ef_construction`; `load_index()` tự nhận diện lại `index_type` và đồng bộ `ef_search`/`ef_construction`.
- **Dynamic Late Fusion (`MultiIndexLateFusion`):** nạp 3 chỉ mục riêng (`cbir_hsv.faiss`, `cbir_lbp.faiss`, `cbir_hog.faiss`), kiểm tra đồng bộ metadata, **cache ma trận vector đã chuẩn hóa ngay khi nạp** để kéo slider trọng số thời gian thực.
- **Chiều động & CLIP lazy:** `dimension=None` tự nhận chiều khi build/load (`cbir_clip.faiss`); `build_offline_index` hỗ trợ `--mode early|late|clip|all` và **fail-fast** trước vòng lặp nếu thiếu `core.features.deep`.

### Đợt 3 (`v2.0` - Phần 2) — Hoàn thành phần lõi & benchmark trên `Corel-1K`
- **Thêm / Xóa tăng dần (Incremental Add / Delete):**
  - `FaissIndexer.add_vectors(vectors, metadata)` và `remove_by_ids(image_ids)`: dùng `remove_ids` trực tiếp trên `IndexFlatIP`; dùng `reset()` + `add()` giữ codebook đã train trên `IndexIVFPQ` để không lệch ID; rebuild từ vector còn lại trên `IndexHNSWFlat` (vì FAISS không hỗ trợ `remove_ids` trên HNSW).
  - `MultiIndexLateFusion.add_vectors(...)` và `remove_by_ids(...)`: đồng bộ cả 3 nhánh HSV/LBP/HOG và cache vector.
  - Cờ CLI `--append` trong `scripts/build_index.py` để nối thêm ảnh mới mà bỏ qua đường dẫn đã lập chỉ mục.
- **Lọc theo metadata (Metadata Filtering):** tham số tùy chọn `labels` và `path_prefix` trên `FaissIndexer.search()` và `MultiIndexLateFusion.search_late_fusion()`; chuẩn hóa đường dẫn `/` để đồng nhất Windows/Linux; tự mở rộng `candidate_k` khi lọc hậu kỳ để không thiếu kết quả.
- **Chỉ mục nén `IndexIVFPQ`:**
  - Hỗ trợ `index_type="ivfpq"` với `nlist`, `pq_m`, `pq_nbits`, `nprobe`; kiểm tra `ntotal >= nlist`.
  - **Zero-padding tự động** lên bội số của `pq_m` (bắt buộc vì `FUSED_DIM = 2302 = 2 × 1151` và `TEXTURE_DIM = 26 = 2 × 13` không chia hết cho `pq_m = 8/16/32`). Zero-padding giữ nguyên giá trị Inner Product / Cosine.
  - Lưu kèm vector gốc `*.vectors.npy` (đã thêm `data/index/*.npy` vào `.gitignore`) để `get_vector_by_id()` (Rocchio) và re-ranking chính xác không bị sai số do nén mất mát.
- **Re-ranking 2 tầng:** tham số tùy chọn `rerank=True`, `rerank_factor=10` (hoặc `candidate_k`) trên `FaissIndexer.search()` để lọc thô ANN ở tầng 1 và xếp hạng lại bằng exact cosine trên vector gốc ở tầng 2.

## 2. Cách chạy CLI

```powershell
# Early fusion (mặc định)
python -m scripts.build_index --dataset data/full_dataset/Corel-1K --index-out data/index/cbir.faiss --meta-out data/index/metadata.pkl

# Late fusion (HSV/LBP/HOG riêng) + HNSW
python -m scripts.build_index --dataset data/full_dataset/Corel-1K --mode late --index-type hnsw

# Chỉ mục nén IVFPQ (kèm file vector gốc .vectors.npy)
python -m scripts.build_index --dataset data/full_dataset/Corel-1K --index-type ivfpq --nlist 16 --pq-m 16 --pq-nbits 8 --nprobe 8

# Nối thêm ảnh mới vào chỉ mục sẵn có
python -m scripts.build_index --dataset data/new_images --append
```

## 3. Kiểm thử & CI

- Cập nhật `.github/workflows/ci-tests.yml` để luồng `4. Khanh (FAISS Indexing)` chạy cả `tests/test_khanh_indexing.py` và `tests/test_faiss_indexing.py`.
- Kết quả chạy cục bộ:
  - `python -m unittest tests/test_khanh_indexing.py tests/test_faiss_indexing.py -v`: **24/24 OK** (`0.089s`).
  - `python -m pytest -q`: **78 passed, 61 subtests passed** (`4.75s`).

Bao phủ kiểm thử: fallback 6 ảnh mẫu khi chưa có `.faiss`, Flat/HNSW/IVFPQ build–save–load (tự nhận diện `index_type` & chiều động), padding `2302 → 2304`, sidecar `.vectors.npy`, re-ranking 2 tầng khớp exact cosine, metadata filter (`labels` / `path_prefix` Windows & POSIX), add/remove đồng bộ trên Flat/HNSW/IVFPQ và `MultiIndexLateFusion`, fail-fast khi thiếu `core.features.deep`, `--append`.

## 4. Kết quả Benchmark thực tế trên `Corel-1K` (1.000 ảnh, 100 truy vấn ngẫu nhiên, `top_k=10`)

- **Build Early (`flat`):** `24.76s` (`total_indexed=1000`, `skipped=0`), `cbir.faiss = 9,208,045 B`.
- **Build Late (`flat`):** `23.37s` (`total_indexed=1000`, `skipped=0`):
  - `cbir_hsv.faiss`: `2,048,045 B`
  - `cbir_lbp.faiss`: `104,045 B`
  - `cbir_hog.faiss`: `7,056,045 B`
  - `metadata.pkl`: `68,285 B`

| Chế độ | Build index | Kích thước file `.faiss` (+ phụ) | Latency avg | Latency p95 | Recall@10 vs Flat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Flat (`IndexFlatIP`)** | — | `9,208,045 B` | `0.302 ms` | `0.397 ms` | `1.000` |
| **HNSW (`M=32, efSearch=64`)** | `0.25s` | `9,479,682 B` | `0.241 ms` | `0.367 ms` | `1.000` |
| **IVFPQ (`nlist=16, pq_m=16, nprobe=8`, no rerank)** | `0.19s` | `2,531,060 B` (`+ 9,208,128 B .vectors.npy`) | `0.181 ms` | `0.250 ms` | `0.693` |
| **IVFPQ + Re-rank (`10x` = 100 ứng viên)** | `0.19s` | (nt) | `0.813 ms` | `0.967 ms` | **`0.995`** |
| **Late Fusion (`MultiIndexLateFusion`, cached)** | — | `9,208,135 B` (3 file) | `4.794 ms` | `5.216 ms` | — |

Toàn bộ chế độ đều đạt rất xa ngưỡng hiệu năng NFR01 (`< 1.000 ms`).

## 5. Giới hạn & việc còn phối hợp

- **Chưa benchmark trên `Corel-10K`:** tập ảnh lớn `Corel-10K` chưa có sẵn trong workspace nên mới đo trên `Corel-1K` (với `pq_nbits=8`, FAISS cũng khuyến nghị tập train lớn hơn 256 điểm/cụm để đạt chất lượng lượng tử hóa tốt nhất).
- **Tích hợp CLIP & UI:** cần `core/features/deep.py` (Triệu Thị Tuyết Mai) cung cấp `extract_clip_features(image_rgb)` để build `cbir_clip.faiss`, và tích hợp `MultiIndexLateFusion`/filter/re-rank vào `app.py` (Nguyễn Việt Hoàng).
