# Báo cáo phần công việc — Bùi Ngọc Tùng Sơn

- **Đề tài:** Hệ thống tìm kiếm ảnh theo nội dung (CBIR) kết hợp đa đặc trưng và phản hồi tương tác (Relevance Feedback) — Nhóm 2 (65HTTT)
- **Thành viên:** Bùi Ngọc Tùng Sơn (`2351160546`)
- **Nhánh Git:** `son-httt` (v1.0 — đã merge PR #5) → `feat/v2-prf-benchmark` (v2.0 Đợt 2 & 3)
- **Tệp phụ trách:**
  - v1.0: `core/feedback/rocchio.py`, `evaluation/metrics.py`
  - v2.0 Đợt 2: `core/feedback/rocchio.py` (thêm PRF), `scripts/run_benchmark.py`
  - v2.0 Đợt 3: `core/feedback/svm_rf.py`, `evaluation/visualize.py`
  - Kiểm thử: `tests/test_son_rocchio_eval.py`, `tests/test_son_v2.py`

---

## 1. Phát biểu bài toán

Trong bài toán CBIR, nếu chỉ trích xuất đặc trưng và so sánh độ tương tự một lần (Vòng 0), kết quả thường gặp **khoảng cách ngữ nghĩa** (*semantic gap*) và yếu ở các lớp ảnh đa cụm (ví dụ `beaches`, `mountains`, `buildings`).

Phần công việc này giải quyết 3 bài toán cốt lõi trên không gian vector đa đặc trưng `2302` chiều:
1. **Phản hồi tương tác nhiều vòng (Relevance Feedback):** Cài đặt **Rocchio**, **Pseudo-Relevance Feedback (PRF)**, **Alpha-Query Expansion (αQE)** và **Linear SVM Active Learning** để liên tục kéo truy vấn về đúng chủ đề người dùng cần.
2. **Đánh giá định lượng tự động:** Tính `Precision@K`, `Recall@K`, `AP`, `mAP` và chạy benchmark leave-one-out tự động trên toàn bộ **1.000 ảnh Corel-1K** (10 lớp × 100 ảnh).
3. **Trực quan hóa chuyên sâu:** Vẽ biểu đồ cột so sánh phương pháp, **PR-Curve** nội suy 11 điểm, **Confusion Matrix Top-K** và **t-SNE 2D** để phân tích rõ độ tách cụm và các cặp lớp hay nhầm.

---

## 2. Những gì đã thực hiện

Toàn bộ thuật toán được **tự cài đặt trực tiếp bằng Python/NumPy** (không phụ thuộc `scikit-learn` hay `umap-learn`), tương thích ngược 100% với chữ ký hàm `v1.0` và hệ thống mã lỗi chuẩn (`core/errors.py`):

### 2.1. `core/feedback/rocchio.py` (Rocchio + PRF)
- Tự cài đặt `rocchio_update` ($\alpha=1.0, \beta=0.75, \gamma=0.15$) gồm `_validate_vector_list`, `_compute_centroid`, `_l2_normalize_1d`.
- Bổ sung `pseudo_relevance_feedback(query_vector, candidate_vectors, top_k=5, ...)`: tự động chọn Top-K ứng viên điểm cao nhất làm `Relevant` mà không cần tích tay.

### 2.2. `core/feedback/svm_rf.py` (SVM Active Learning + αQE)
- `alpha_query_expansion`: mở rộng truy vấn có trọng số lũy thừa $(q^T d_j)_+^\alpha$ giảm nhiễu cho lớp đa cụm.
- `LinearSVMFeedback`: tự cài đặt **Linear SVM (L2-regularized Hinge Loss)** bằng subgradient descent; hỗ trợ `select_active_samples()` theo **Uncertainty Sampling** (chọn ảnh có biên $|w^T x + b|$ nhỏ nhất sát siêu phẳng phân tách để hỏi người dùng vòng kế tiếp).
- `svm_active_feedback_update`: API tiện lợi chạy trọn một vòng xếp hạng & gợi ý mẫu.

### 2.3. `evaluation/metrics.py` & `evaluation/visualize.py`
- `metrics.py`: cài đặt thuần Python `precision_at_k`, `recall_at_k`, `average_precision`, `mean_average_precision` và biểu đồ tiến triển `evaluate_feedback_rounds`.
- `visualize.py`: cài đặt `compute_precision_recall_curve`, `plot_precision_recall_curve`, `compute_confusion_matrix_topk`, `plot_confusion_matrix_topk`, `compute_pca_2d`, `compute_tsne_2d` (t-SNE 2D thuần NumPy theo van der Maaten & Hinton 2008) và `plot_embedding_2d`.

### 2.4. `scripts/run_benchmark.py`
- Quét toàn bộ Corel-1K (`1.000` ảnh), chạy leave-one-out so sánh: `HSV Only`, `LBP Only`, `HOG Only`, `Early Fusion`, `Late Fusion`, `Early + PRF`, `Early + Rocchio (R1/R2)`, `Early + SVM RF (R1)` (tự động nạp thêm `CLIP` nếu tồn tại `data/index/cbir_clip.faiss`).
- Xuất CSV (`benchmark_summary.csv`, `benchmark_per_class.csv`) và 4 biểu đồ PNG tại `data/benchmark/`.

---

## 3. Kết quả thu được

### 3.1. Kiểm thử tự động
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **75/75 test PASS** trong `9.998s` (toàn bộ 62 test `v1.0` của cả 5 thành viên + 13 test mới `v2.0` trong `tests/test_son_v2.py`).
- Lập chỉ mục FAISS offline trên toàn bộ **1.000/1.000 ảnh Corel-1K** (`skipped: 0`).

### 3.2. Benchmark thực tế trên Corel-1K (1.000 ảnh, 10 lớp, leave-one-out, Top-10)
Trọng số đa đặc trưng mặc định: `(HSV=0.4, LBP=0.3, HOG=0.3)`.

| Phương pháp | Precision@10 | Recall@10 | mAP | Thời gian TB/truy vấn |
| :--- | :---: | :---: | :---: | :---: |
| `HOG Only` (1764d) | 33.42% | 3.38% | 22.68% | 0.02 ms |
| `LBP Only` (26d) | 50.41% | 5.09% | 34.25% | 0.00 ms |
| `HSV Only` (512d) | 62.75% | 6.34% | 44.75% | 0.01 ms |
| `Early Fusion` (2302d) | 66.60% | 6.73% | 47.90% | 0.02 ms |
| `Late Fusion` (0.4/0.3/0.3) | 66.60% | 6.73% | 47.90% | 0.01 ms |
| `Early + PRF (Top-5)` | 66.51% | 6.72% | **48.71%** | 1.12 ms |
| `Early + Rocchio (R1)` | 75.62% | 7.64% | 52.92% | 1.11 ms |
| `Early + SVM RF (R1)` | **76.75%** | **7.75%** | **53.00%** | 10.09 ms |
| `Early + Rocchio (R2)` | **80.39%** | **8.12%** | **55.30%** | 1.58 ms |

> *Ghi chú:* `Early Fusion` và `Late Fusion` cho cùng kết quả khi các vector nhánh đều chuẩn hóa L2 và ghép bằng trọng số $\sqrt{w_i}$ (tích vô hướng vector ghép bằng đúng tổng có trọng số các cosine từng nhánh). Sau 2 vòng phản hồi Rocchio, `Precision@10` tăng từ **66.60% → 80.39% (+13.79%)** và `mAP` tăng từ **47.90% → 55.30% (+7.40%)**. Ở vòng 1, **Linear SVM RF** đạt `76.75%` vượt Rocchio R1 (`75.62%`). Toàn bộ thời gian xử lý đều **< 11 ms**, đạt xa ngưỡng **NFR01 (< 500 ms)**.

### 3.3. Nhận xét từ Confusion Matrix & t-SNE 2D
- Các lớp tách cụm rất rõ trên t-SNE 2D và đạt độ chính xác Top-10 cao: `dinosaurs` (**0.98**), `horses` (**0.96**), `flowers` (**0.86**), `africans` (**0.75**), `food` (**0.69**), `elephants` (**0.66**).
- Các lớp bị chồng lấn nền trời/đất/cảnh quan: `beaches` (**0.37** — nhầm sang `mountains` `0.19`, `buildings` `0.15`) và `mountains` (**0.40** — nhầm sang `beaches` `0.18`, `buildings` `0.16`).
- Biểu đồ đã xuất tại `data/benchmark/`: `benchmark_comparison.png`, `pr_curve.png`, `confusion_matrix_topk.png`, `tsne_corel1k.png`.
