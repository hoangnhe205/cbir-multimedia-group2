# Báo cáo phần công việc — Bùi Ngọc Tùng Sơn

- **Đề tài:** Hệ thống tìm kiếm ảnh theo nội dung (CBIR) kết hợp đa đặc trưng và phản hồi tương tác (Relevance Feedback) — Nhóm 2 (65HTTT)
- **Thành viên:** Bùi Ngọc Tùng Sơn (`2351160546`)
- **Nhánh Git:** `feature/feedback-eval`
- **Tệp phụ trách:**
  - `core/feedback/rocchio.py`
  - `evaluation/metrics.py`

---

## 1. Phát biểu bài toán

Trong bài toán CBIR, nếu chỉ trích xuất đặc trưng và so sánh độ tương tự một lần (Vòng 0), kết quả thường gặp **khoảng cách ngữ nghĩa** (*semantic gap*): ảnh có màu sắc hoặc bố cục gần nhau nhưng khác chủ đề người dùng mong muốn.

Phần công việc này giải quyết hai bài toán trực tiếp trên không gian vector đa đặc trưng `2302` chiều đã chuẩn hóa L2:
1. **Phản hồi tương tác nhiều vòng (Relevance Feedback):** Cập nhật vector truy vấn $\vec{q}_{\text{new}}$ từ tập ảnh người dùng đánh dấu *Phù hợp* ($D_r$) và *Không phù hợp* ($D_{nr}$) để kéo truy vấn về phía nhóm đúng và đẩy xa nhóm sai.
2. **Đánh giá định lượng & trực quan hóa:** Tính các chỉ số `Precision@K`, `Recall@K`, `AP`, `mAP` dựa trên nhãn ground-truth và vẽ biểu đồ theo dõi xu hướng cải thiện qua từng vòng phản hồi.

---

## 2. Những gì đã thực hiện

Toàn bộ thuật toán cốt lõi được **tự cài đặt trực tiếp từ công thức toán học** (không gọi hàm thư viện ML/IR có sẵn như `scikit-learn`), tuân thủ đúng chữ ký hàm (Mục 3.4) và mã lỗi chuẩn (`core/errors.py`):

### 2.1. Thuật toán Rocchio (`core/feedback/rocchio.py`)
- Tự cài đặt hàm `rocchio_update(query_vector, relevant_vectors, irrelevant_vectors, alpha=1.0, beta=0.75, gamma=0.15)` cùng các hàm phụ trợ `_validate_vector_list`, `_compute_centroid`, `_l2_normalize_1d`:
  $$\vec{q}_{\text{new}} = \alpha \vec{q}_{\text{old}} + \frac{\beta}{|D_r|} \sum_{\vec{d}_j \in D_r} \vec{d}_j - \frac{\gamma}{|D_{nr}|} \sum_{\vec{d}_k \in D_{nr}} \vec{d}_k$$
- Xử lý đầy đủ 3 tình huống phản hồi: có cả $D_r$ và $D_{nr}$, chỉ có $D_r$, hoặc chỉ có $D_{nr}$.
- Tự chuẩn hóa L2 vector kết quả ($\vec{v} / \sqrt{\sum v_i^2}$) về `float32` để đồng bộ với độ đo Cosine trên `faiss.IndexFlatIP` (BR05, BR06).
- Kiểm tra ràng buộc đầu vào: danh sách phản hồi rỗng, tham số âm/không hữu hạn, vector chứa `NaN`/`Inf` hoặc lệch số chiều → ném `InvalidFeedbackError` (`ERR_FEEDBACK_INVALID`, BR04).

### 2.2. Bộ thước đo đánh giá & biểu đồ (`evaluation/metrics.py`)
- Tự cài đặt thuần Python 4 chỉ số đánh giá trong đoạn `[0.0, 1.0]`:
  - `precision_at_k(retrieved_labels, query_label, k)`: tỷ lệ ảnh đúng nhãn trong Top-K.
  - `recall_at_k(retrieved_labels, query_label, total_relevant, k)`: tỷ lệ ảnh đúng trong Top-K trên tổng số ảnh cùng lớp trong kho.
  - `average_precision(retrieved_labels, query_label)`: trung bình Precision tại các vị trí xuất hiện ảnh đúng.
  - `mean_average_precision(all_retrieved_labels, query_labels)`: trung bình AP trên nhiều truy vấn.
- Kiểm tra dữ liệu đầu vào (`k <= 0`, `total_relevant <= 0`, nhãn rỗng, danh sách kết quả rỗng hoặc lệch độ dài) → ném `EvaluationDataError` (`ERR_EVALUATION_DATA`).
- Cài đặt `evaluate_feedback_rounds(rounds_metrics)` trả về `matplotlib.figure.Figure` hiển thị trực tiếp trên Streamlit (`st.pyplot`), có đường biểu diễn 3 chỉ số `Precision@K`, `Recall@K`, `mAP` kèm nhãn số liệu trên từng điểm dữ liệu qua các vòng.

---

## 3. Kết quả thu được

### 3.1. Kiểm thử đơn vị và tích hợp giao diện
Chạy trong môi trường ảo `venv` (Python 3.11.9):

```powershell
.\venv\Scripts\python.exe -m unittest tests/test_son_rocchio_eval.py -v
.\venv\Scripts\python.exe -m unittest tests/test_ui_ac03.py -v
```

| Bộ kiểm thử | Số test case | Kết quả | Thời gian |
| :--- | :---: | :---: | :---: |
| `tests/test_son_rocchio_eval.py` (Rocchio, Metrics, Biểu đồ, Ngoại lệ) | 19 | **19/19 Pass** | 0.23s |
| `tests/test_ui_ac03.py` (Tích hợp UI Streamlit & BR04/AC03) | 2 | **2/2 Pass** | 6.77s |

### 3.2. Kiểm chứng định lượng & hiệu năng (NFR01)
Thử nghiệm mô phỏng kho `1.000` vector `2302` chiều (10 lớp × 100 ảnh, tương ứng quy mô tập **Corel-1K**) trên `faiss.IndexFlatIP`, chạy 50 truy vấn qua 3 vòng phản hồi (`Top-10`, $\alpha=1.0, \beta=0.75, \gamma=0.15$):

| Vòng phản hồi | Precision@10 | Recall@10 | mAP |
| :--- | :---: | :---: | :---: |
| **Vòng 0** (Truy vấn gốc) | 18.80% | 1.88% | 80.63% |
| **Vòng 1** (Sau Rocchio lần 1) | 24.80% | 2.48% | 89.88% |
| **Vòng 2** (Sau Rocchio lần 2) | **28.80%** | **2.88%** | **94.04%** |

- **Tốc độ xử lý `rocchio_update`:** trung bình **`0.11 ms`**, tối đa **`0.36 ms`** — đạt xa yêu cầu phi chức năng **NFR01 (< 500 ms)**.
- **Dữ liệu kiểm thử Corel-1K:** đã giải nén đủ 10 lớp (`1.000` ảnh) vào `data/full_dataset/<ten_lop>/` để sẵn sàng chạy đánh giá thực tế sau khi các module trích xuất đặc trưng của nhóm hoàn thiện.
