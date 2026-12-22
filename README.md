# Hệ thống Lập chỉ mục và Tìm kiếm Ảnh Tương tự theo Nội dung (CBIR) kết hợp Đa đặc trưng và Phản hồi Tương tác (Relevance Feedback)

> **Đồ án môn học:** Đa phương tiện — **Nhóm 2 (Lớp 65HTTT)**  
> **Công nghệ sử dụng:** Python, Streamlit, OpenCV (`opencv-python`), Pillow, scikit-image, NumPy, FAISS (`faiss-cpu`), Matplotlib.

---

## 1. Giới thiệu, Mục tiêu (OBJ) & Phạm vi Hệ thống

### 1.1. Tổng quan bài toán
Tìm kiếm ảnh dựa trên nội dung (**Content-Based Image Retrieval — CBIR**) cho phép truy xuất các hình ảnh có nội dung thị giác tương đồng với một ảnh truy vấn mà không cần phụ thuộc hoàn toàn vào từ khóa văn bản. Tuy nhiên, nếu chỉ dùng một đặc trưng thị giác đơn lẻ (chỉ màu sắc hoặc chỉ hình dạng) thường gây ra "khoảng cách ngữ nghĩa" (*semantic gap*).

Đề tài của **Nhóm 2 (65HTTT)** xây dựng một hệ thống CBIR hoàn chỉnh kết hợp:
1. **Đa đặc trưng có trọng số (Weighted Multi-Feature Fusion):** Màu sắc (**HSV Color Histogram**), Kết cấu (**Local Binary Patterns — LBP**) và Hình dạng (**Histogram of Oriented Gradients — HOG**).
2. **Lập chỉ mục & truy vấn tốc độ cao:** Sử dụng thư viện **FAISS (`IndexFlatIP`)** trên các vector đặc trưng đã chuẩn hóa L2 (tương đương độ tương đồng Cosine).
3. **Phản hồi tương tác nhiều vòng (Relevance Feedback):** Áp dụng thuật toán **Rocchio** cho phép người dùng đánh dấu ảnh *Phù hợp (Relevant)* / *Không phù hợp (Irrelevant)* để liên tục tinh chỉnh truy vấn.
4. **Đánh giá định lượng:** Đo lường hiệu năng truy vấn bằng **Precision@K**, **Recall@K**, **AP/mAP** và trực quan hóa bằng **Matplotlib**.

### 1.2. Mục tiêu dự án (OBJ)
| Mã | Mục tiêu | Mô tả chi tiết |
| :--- | :--- | :--- |
| **OBJ01** | Trích xuất & ghép đa đặc trưng | Cài đặt chuẩn hóa 3 bộ trích xuất HSV, LBP, HOG và cơ chế ghép vector có trọng số linh hoạt. |
| **OBJ02** | Lập chỉ mục & tìm kiếm nhanh | Xây dựng luồng lập chỉ mục offline và truy vấn Top-K trực tuyến sử dụng FAISS. |
| **OBJ03** | Thu hẹp khoảng cách ngữ nghĩa | Tích hợp vòng lặp phản hồi tương tác Rocchio giúp cải thiện độ chính xác kết quả qua từng vòng tìm kiếm. |
| **OBJ04** | Đánh giá & trực quan hóa | Xây dựng bộ thước đo Precision@K, Recall@K, mAP và biểu đồ so sánh hiệu quả giữa các vòng phản hồi. |
| **OBJ05** | Giao diện trực quan & dễ mở rộng | Xây dựng ứng dụng web Streamlit phân tầng sạch sẽ, thuận tiện cho 5 thành viên phát triển song song qua Git. |

### 1.3. Phạm vi ảnh hỗ trợ
- **Định dạng hỗ trợ:** `.jpg`, `.jpeg`, `.png` (không phân biệt chữ hoa/thường).
- **Hệ màu & kích thước xử lý chuẩn:** Mọi ảnh đầu vào (kể cả ảnh Grayscale hoặc RGBA có kênh alpha) đều được chuyển về hệ màu **RGB** và thay đổi kích thước về **256 × 256 pixels**.
- **Giới hạn dung lượng:** Tối đa **10 MB / ảnh** cho ảnh tải lên truy vấn.
- **Ngoài phạm vi:** Không hỗ trợ tìm kiếm video, ảnh động (`.gif`), định dạng ảnh thô (`.raw`, `.tiff`, `.webp`), hoặc truy vấn bằng văn bản (Text-to-Image).

### 1.4. Hướng dẫn cài đặt & chạy nhanh (Quickstart)
```bash
# 1. Kích hoạt môi trường ảo (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 3. (Tùy chọn) Chạy lập chỉ mục offline trên thư mục ảnh mẫu
python -m scripts.build_index --dataset data/sample_images --index-out data/index/cbir.faiss --meta-out data/index/metadata.pkl

# 4. Khởi chạy giao diện Streamlit
streamlit run app.py
```

---

## 2. Yêu cầu Chức năng (FR01 – FR10)

| Mã FR | Tên chức năng | Mô tả chi tiết | Đầu vào | Đầu ra | Module phụ trách |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FR01** | Lập chỉ mục Offline | Quét thư mục ảnh, trích xuất đa đặc trưng, xây dựng FAISS index và lưu file `.faiss` + metadata `.pkl`. | Thư mục ảnh, bộ trọng số mặc định | File `cbir.faiss`, `metadata.pkl`, báo cáo số ảnh thành công/bỏ qua | `scripts/build_index.py`, `core/indexing/indexer.py` |
| **FR02** | Tải ảnh truy vấn | Cho phép người dùng tải ảnh từ máy tính (JPG/PNG) hoặc chọn nhanh ảnh mẫu để tìm kiếm. | File ảnh tải lên hoặc ảnh mẫu | Ảnh hiển thị xem trước và lưu tạm trong `st.session_state` | `app.py` |
| **FR03** | Tiền xử lý & kiểm tra ảnh | Kiểm tra định dạng, dung lượng (≤ 10MB), chuyển hệ màu RGB và resize về 256×256. | Đường dẫn file / bytes ảnh | Mảng `np.ndarray` `(256, 256, 3)` `uint8` hoặc mã lỗi chuẩn | `core/image_utils.py`, `core/errors.py` |
| **FR04** | Chọn trọng số 3 đặc trưng | Cho phép người dùng điều chỉnh thanh trượt trọng số HSV, LBP, HOG trên sidebar và tự chuẩn hóa tổng bằng 1. | 3 giá trị slider `(w_hsv, w_lbp, w_hog)` | Bộ trọng số hợp lệ chuẩn hóa và vector ghép 2302 chiều | `app.py`, `core/features/fusion.py` |
| **FR05** | Tìm kiếm ảnh Top-K | Trích xuất vector truy vấn và tìm kiếm Top-K ảnh gần nhất trên FAISS theo độ tương đồng Cosine. | Vector truy vấn 1D `float32`, `top_k` | Danh sách Top-K ảnh gồm `image_id`, `image_path`, `label`, `score` | `core/indexing/indexer.py` |
| **FR06** | Hiển thị lưới kết quả | Hiển thị các ảnh kết quả theo dạng lưới 3 cột kèm thứ hạng, nhãn lớp và điểm tương đồng. | Danh sách kết quả Top-K | Giao diện lưới ảnh trực quan trên Streamlit | `app.py` |
| **FR07** | Đánh dấu Relevant / Irrelevant | Cung cấp checkbox *Relevant (Phù hợp)* và *Irrelevant (Không phù hợp)* cho từng ảnh kết quả. | Tương tác tích chọn của người dùng | Hai danh sách `relevant_ids` và `irrelevant_ids` (không trùng nhau) | `app.py` |
| **FR08** | Cập nhật truy vấn Rocchio nhiều vòng | Áp dụng thuật toán Rocchio cập nhật vector truy vấn và tìm kiếm lại nhiều vòng liên tiếp (Vòng 1, 2, ...). | `query_vector`, tập vector Relevant/Irrelevant, `(alpha, beta, gamma)` | Vector truy vấn mới đã chuẩn hóa L2 và kết quả xếp hạng mới | `core/feedback/rocchio.py`, `app.py` |
| **FR09** | Đánh giá Precision@K, Recall@K, mAP | Tính toán các chỉ số độ chính xác, độ bao phủ, AP và mAP dựa trên nhãn ground-truth. | Danh sách nhãn kết quả, nhãn truy vấn, `k`, `total_relevant` | Các giá trị số thực trong `[0.0, 1.0]` hiển thị qua `st.metric` | `evaluation/metrics.py` |
| **FR10** | Biểu đồ tiến triển & đặt lại phiên | Vẽ biểu đồ Matplotlib so sánh hiệu năng qua các vòng phản hồi; hỗ trợ nút đặt lại phiên tìm kiếm. | Lịch sử chỉ số các vòng (`rounds_metrics`) | Biểu đồ đường/cột hiển thị trên tab Đánh giá; reset `st.session_state` | `evaluation/metrics.py`, `app.py` |

---

## 3. Kiến trúc Hệ thống 4 Tầng, Cây Thư mục & Quy ước Kỹ thuật

### 3.1. Kiến trúc 4 tầng
```text
┌───────────────────────────────────────────────────────────────────────────┐
│ TẦNG 1: GIAO DIỆN NGƯỜI DÙNG (Presentation / UI Layer)                   │
│   • app.py (Streamlit): Sidebar cấu hình, Upload ảnh, Lưới Top-K,        │
│     Checkbox Relevant/Irrelevant, quản lý st.session_state, Tab Đánh giá │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │ gọi hàm nghiệp vụ & bắt CBIRError
┌─────────────────────────────────────▼─────────────────────────────────────┐
│ TẦNG 2: NGHIỆP VỤ LÕI (Business Logic Layer)                              │
│   • core/features/  : color.py (HSV), texture.py (LBP),                   │
│                       shape.py (HOG), fusion.py (Weighted Fusion)         │
│   • core/indexing/  : indexer.py (FaissIndexer - build/save/load/search)  │
│   • core/feedback/  : rocchio.py (Rocchio Relevance Feedback)             │
│   • evaluation/     : metrics.py (Precision@K, Recall@K, AP, mAP, Plot)   │
│   • scripts/        : build_index.py (Lập chỉ mục Offline)                │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │ tiền xử lý ảnh & chuẩn hóa vector
┌─────────────────────────────────────▼─────────────────────────────────────┐
│ TẦNG 3: XỬ LÝ ẢNH & LỖI CHUẨN (Image Utility & Error Layer)              │
│   • core/image_utils.py : validate JPG/PNG, resize 256x256 RGB, L2 norm   │
│   • core/errors.py      : CBIRError & 8 Custom Exception chuẩn            │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │ sử dụng trực tiếp
┌─────────────────────────────────────▼─────────────────────────────────────┐
│ TẦNG 4: THƯ VIỆN NỀN TẢNG (Libraries & Runtime Layer)                     │
│   Python | Streamlit | OpenCV | Pillow | scikit-image | NumPy |           │
│   FAISS (faiss-cpu) | Matplotlib                                          │
└───────────────────────────────────────────────────────────────────────────┘
```

### 3.2. Cây thư mục dự án
```text
cbir-multimedia-group2/
├── app.py                          # Tầng 1: Giao diện Streamlit & st.session_state
├── requirements.txt                # Danh sách thư viện Python
├── README.md                       # Tài liệu đặc tả hệ thống (8 mục)
├── .gitignore                      # Loại trừ venv, full_dataset, *.faiss, *.pkl
├── core/                           # Tầng 2 & 3: Nghiệp vụ lõi & xử lý ảnh
│   ├── __init__.py
│   ├── errors.py                   # Hệ thống mã lỗi và Custom Exception chuẩn
│   ├── image_utils.py              # Validate ảnh, chuyển RGB 256x256, chuẩn hóa L2
│   ├── features/
│   │   ├── __init__.py
│   │   ├── color.py                # Trích xuất đặc trưng màu sắc HSV Histogram
│   │   ├── texture.py              # Trích xuất đặc trưng kết cấu LBP
│   │   ├── shape.py                # Trích xuất đặc trưng hình dạng HOG
│   │   └── fusion.py               # Kiểm tra trọng số & ghép đa đặc trưng
│   ├── indexing/
│   │   ├── __init__.py
│   │   └── indexer.py              # Lớp FaissIndexer (lập chỉ mục & tìm kiếm)
│   └── feedback/
│       ├── __init__.py
│       └── rocchio.py              # Cập nhật vector truy vấn theo Rocchio
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                  # Precision@K, Recall@K, AP, mAP & biểu đồ
├── scripts/
│   ├── __init__.py
│   └── build_index.py              # Script chạy lập chỉ mục Offline
└── data/
    ├── sample_images/              # 6 ảnh mẫu PNG dùng để kiểm thử nhanh giao diện
    │   ├── sample_blue.png
    │   ├── sample_cyan.png
    │   ├── sample_green.png
    │   ├── sample_magenta.png
    │   ├── sample_red.png
    │   └── sample_yellow.png
    ├── full_dataset/               # (Git-ignored) Tập ảnh lớn thực tế
    └── index/                      # (Git-ignored *.faiss, *.pkl) Chỉ mục FAISS
        └── .gitkeep
```

### 3.3. Quy ước dữ liệu chuẩn
| Thành phần | Quy ước chuẩn | Ghi chú |
| :--- | :--- | :--- |
| **Ảnh đầu vào đã tiền xử lý** | `np.ndarray`, shape `(256, 256, 3)`, dtype `uint8`, không gian màu **RGB** | Xuất từ `load_and_preprocess_image()` |
| **Vector đặc trưng màu sắc (HSV)** | `np.ndarray` 1D, dtype `float32`, shape `(512,)`, chuẩn hóa **L2** | Mặc định `bins=(8, 8, 8)` |
| **Vector đặc trưng kết cấu (LBP)** | `np.ndarray` 1D, dtype `float32`, shape `(26,)`, chuẩn hóa **L2** | Uniform LBP `P=24, R=3` (`P + 2 = 26`) |
| **Vector đặc trưng hình dạng (HOG)** | `np.ndarray` 1D, dtype `float32`, shape `(1764,)`, chuẩn hóa **L2** | `orientations=9`, `pixels_per_cell=(32,32)`, `cells_per_block=(2,2)` |
| **Vector đa đặc trưng ghép (Fused)** | `np.ndarray` 1D, dtype `float32`, shape `(2302,)`, chuẩn hóa **L2** | `512 + 26 + 1764 = 2302`, dùng với `faiss.IndexFlatIP` |
| **Ma trận chỉ mục FAISS** | `np.ndarray` 2D C-contiguous, shape `(N, 2302)`, dtype `float32` | Mỗi hàng là 1 vector L2-normalized |
| **Metadata ảnh (`metadata.pkl`)** | `List[Dict[str, Any]]`: `{"image_id": int, "image_path": str, "label": str}` | Thứ tự khớp 1-1 với chỉ số hàng trong FAISS |

### 3.4. Bảng chữ ký hàm chuẩn (API Contract giữa các thành viên)

| Module | Hàm / Lớp | Tham số đầu vào (Input) | Giá trị trả về (Output) | Ngoại lệ có thể ném |
| :--- | :--- | :--- | :--- | :--- |
| `core/image_utils.py` | `validate_image_file` | `source: str \| Path \| bytes \| BinaryIO`, `filename: Optional[str] = None` | `bool` (`True` nếu hợp lệ) | `InvalidImageError`, `ImageSizeLimitError` |
| `core/image_utils.py` | `load_and_preprocess_image` | `source`, `target_size: Tuple[int, int] = (256, 256)`, `filename: Optional[str] = None` | `np.ndarray` `(256, 256, 3)` `uint8` RGB | `InvalidImageError`, `ImageSizeLimitError` |
| `core/image_utils.py` | `l2_normalize` | `vector: np.ndarray` | `np.ndarray` 1D `float32` (L2 = 1.0) | — |
| `core/features/color.py` | `extract_hsv_histogram` | `image_rgb: np.ndarray`, `bins: Tuple[int, int, int] = (8, 8, 8)` | `np.ndarray` `(512,)` `float32` L2 | `FeatureExtractionError` |
| `core/features/texture.py` | `extract_lbp_features` | `image_rgb: np.ndarray`, `num_points: int = 24`, `radius: int = 3` | `np.ndarray` `(26,)` `float32` L2 | `FeatureExtractionError` |
| `core/features/shape.py` | `extract_hog_features` | `image_rgb: np.ndarray`, `orientations: int = 9`, `pixels_per_cell=(32, 32)`, `cells_per_block=(2, 2)` | `np.ndarray` `(1764,)` `float32` L2 | `FeatureExtractionError` |
| `core/features/fusion.py` | `validate_weights` | `weights: Tuple[float, float, float]` | `Tuple[float, float, float]` (tổng = 1.0) | `InvalidWeightError` |
| `core/features/fusion.py` | `fuse_features` | `color_vec`, `texture_vec`, `shape_vec`, `weights = (0.4, 0.3, 0.3)` | `np.ndarray` `(2302,)` `float32` L2 | `InvalidWeightError`, `FeatureExtractionError` |
| `core/features/fusion.py` | `extract_all_features` | `image_rgb: np.ndarray`, `weights = (0.4, 0.3, 0.3)` | `np.ndarray` `(2302,)` `float32` L2 | `InvalidWeightError`, `FeatureExtractionError` |
| `core/indexing/indexer.py` | `FaissIndexer.build_index` | `vectors: np.ndarray` `(N, 2302)`, `metadata: List[Dict]` | `None` | `IndexDimensionMismatchError` |
| `core/indexing/indexer.py` | `FaissIndexer.save_index` | `index_path: str \| Path`, `metadata_path: str \| Path` | `None` | `CBIRError` |
| `core/indexing/indexer.py` | `FaissIndexer.load_index` | `index_path: str \| Path`, `metadata_path: str \| Path` | `None` | `IndexNotFoundError` |
| `core/indexing/indexer.py` | `FaissIndexer.search` | `query_vector: np.ndarray` `(2302,)`, `top_k: int = 10` | `List[Dict]` (`image_id`, `image_path`, `label`, `score`) | `IndexDimensionMismatchError` |
| `core/indexing/indexer.py` | `FaissIndexer.get_vector_by_id` | `image_id: int` | `np.ndarray` `(2302,)` `float32` L2 | `IndexNotFoundError` |
| `scripts/build_index.py` | `build_offline_index` | `dataset_dir`, `index_path`, `metadata_path`, `weights = (0.4, 0.3, 0.3)` | `Dict[str, Any]` (`total_indexed`, `skipped`, ...) | `CBIRError` |
| `core/feedback/rocchio.py` | `rocchio_update` | `query_vector`, `relevant_vectors`, `irrelevant_vectors`, `alpha=1.0`, `beta=0.75`, `gamma=0.15` | `np.ndarray` `(2302,)` `float32` L2 | `InvalidFeedbackError` |
| `evaluation/metrics.py` | `precision_at_k` | `retrieved_labels: List[str]`, `query_label: str`, `k: int` | `float` `[0.0, 1.0]` | `EvaluationDataError` |
| `evaluation/metrics.py` | `recall_at_k` | `retrieved_labels: List[str]`, `query_label: str`, `total_relevant: int`, `k: int` | `float` `[0.0, 1.0]` | `EvaluationDataError` |
| `evaluation/metrics.py` | `average_precision` | `retrieved_labels: List[str]`, `query_label: str` | `float` `[0.0, 1.0]` | `EvaluationDataError` |
| `evaluation/metrics.py` | `mean_average_precision` | `all_retrieved_labels: List[List[str]]`, `query_labels: List[str]` | `float` `[0.0, 1.0]` | `EvaluationDataError` |
| `evaluation/metrics.py` | `evaluate_feedback_rounds` | `rounds_metrics: Dict[int, Dict[str, float]]` | `matplotlib.figure.Figure` | `EvaluationDataError` |

### 3.5. Bảng mã lỗi chuẩn (`core/errors.py`)
Mọi ngoại lệ nghiệp vụ đều kế thừa từ lớp cơ sở `CBIRError` có cấu trúc `{code, message, details}`:

| Mã lỗi (`code`) | Lớp Exception | Điều kiện phát sinh | Hướng xử lý trên UI / Script |
| :--- | :--- | :--- | :--- |
| `ERR_CBIR_INTERNAL` | `CBIRError` | Lỗi tổng quát không xác định trong lõi CBIR. | Hiển thị cảnh báo lỗi và ghi log chi tiết. |
| `ERR_INVALID_IMAGE` | `InvalidImageError` | File không tồn tại, ảnh hỏng dữ liệu, hoặc sai định dạng (không phải JPG/PNG). | Báo lỗi thân thiện trên UI; bỏ qua ảnh & tăng biến `skipped` khi chạy offline. |
| `ERR_IMAGE_TOO_LARGE` | `ImageSizeLimitError` | Dung lượng file ảnh vượt quá 10MB (vi phạm BR02). | Yêu cầu người dùng chọn ảnh nhẹ hơn ≤ 10MB. |
| `ERR_FEATURE_EXTRACTION` | `FeatureExtractionError` | Mảng ảnh sai shape/channel hoặc lỗi khi tính HSV/LBP/HOG/Fusion. | Chặn truy vấn và thông báo chi tiết nhánh đặc trưng bị lỗi. |
| `ERR_INVALID_WEIGHT` | `InvalidWeightError` | Trọng số chứa giá trị âm hoặc tổng 3 trọng số bằng 0 (vi phạm BR03). | Hiển thị cảnh báo đỏ ở Sidebar và không cho chạy truy vấn. |
| `ERR_INDEX_NOT_FOUND` | `IndexNotFoundError` | Thiếu file `.faiss` hoặc `.pkl` khi nạp chỉ mục. | Tự động chuyển sang chế độ ảnh mẫu hoặc nhắc chạy `scripts/build_index.py`. |
| `ERR_INDEX_DIMENSION_MISMATCH` | `IndexDimensionMismatchError` | Số chiều vector truy vấn khác số chiều của chỉ mục FAISS (`!= 2302`). | Thông báo lệch cấu hình đặc trưng và yêu cầu lập chỉ mục lại. |
| `ERR_FEEDBACK_INVALID` | `InvalidFeedbackError` | Không tích chọn ảnh nào khi nhấn Rocchio hoặc tích trùng cả Relevant & Irrelevant (vi phạm BR04). | Giữ nguyên kết quả hiện tại và yêu cầu người dùng chỉnh lại lựa chọn. |
| `ERR_EVALUATION_DATA` | `EvaluationDataError` | Tham số `k <= 0`, `total_relevant <= 0`, thiếu nhãn ground-truth hoặc dữ liệu rỗng. | Hiển thị cảnh báo trong tab Đánh giá. |

---

## 4. Luồng Xử lý Chính (PlantUML Sequence Diagrams)

### 4.1. Luồng (a): Lập chỉ mục Offline (`scripts/build_index.py`)
```plantuml
@startuml
title Luồng (a): Lập chỉ mục Offline (Offline Indexing Pipeline)
actor "Quản trị viên / Dev" as Admin
participant "scripts/build_index.py" as Script
participant "core/image_utils.py" as ImgUtils
participant "core/features/fusion.py\n(color, texture, shape)" as Features
participant "core/indexing/indexer.py\n(FaissIndexer)" as Indexer
database "File System\n(data/index/)" as FS

Admin -> Script: Chạy CLI build_index.py\n(--dataset, --index-out, --meta-out, --weights)
activate Script
Script -> FS: Quét đệ quy file (.jpg, .jpeg, .png)
loop Với từng file ảnh trong dataset
    Script -> ImgUtils: load_and_preprocess_image(img_path)
    activate ImgUtils
    alt Ảnh hợp lệ
        ImgUtils --> Script: image_rgb (256x256x3, uint8)
        deactivate ImgUtils
        Script -> Features: extract_all_features(image_rgb, weights)
        activate Features
        Features -> Features: extract_hsv_histogram() -> 512d\nextract_lbp_features() -> 26d\nextract_hog_features() -> 1764d
        Features -> Features: fuse_features() + L2 normalize
        Features --> Script: vector (2302, float32)
        deactivate Features
        Script -> Script: Lưu vector vào list & ghi metadata (id, path, label)
    else Ảnh hỏng / quá dung lượng (InvalidImageError)
        ImgUtils --> Script: ném CBIRError
        Script -> Script: Ghi cảnh báo & tăng biến skipped
    end
end
Script -> Indexer: build_index(matrix_Nx2302, metadata)
activate Indexer
Indexer -> Indexer: Khởi tạo faiss.IndexFlatIP(2302)\nvà add(matrix)
Indexer --> Script: Hoàn tất build
Script -> Indexer: save_index(index_path, metadata_path)
Indexer -> FS: Ghi cbir.faiss & metadata.pkl
Indexer --> Script: Lưu thành công
deactivate Indexer
Script --> Admin: In thống kê (total_indexed, skipped)
deactivate Script
@enduml
```

### 4.2. Luồng (b): Tìm kiếm Online & Phản hồi Tương tác (Relevance Feedback - Rocchio)
```plantuml
@startuml
title Luồng (b): Tìm kiếm Online & Phản hồi Tương tác nhiều vòng (Rocchio)
actor "Người dùng" as User
participant "app.py\n(Streamlit UI + session_state)" as UI
participant "core/image_utils.py" as ImgUtils
participant "core/features/fusion.py" as Features
participant "core/indexing/indexer.py" as Indexer
participant "core/feedback/rocchio.py" as Rocchio

== Vòng 0: Tìm kiếm ban đầu ==
User -> UI: Chỉnh trọng số (HSV, LBP, HOG), Top-K\nvà tải lên ảnh truy vấn
User -> UI: Nhấn "Tìm kiếm ảnh tương tự (Vòng 0)"
activate UI
UI -> ImgUtils: load_and_preprocess_image(bytes)
ImgUtils --> UI: image_rgb (256x256x3)
UI -> Features: extract_all_features(image_rgb, weights)
Features --> UI: q_0 (2302, float32, L2)
UI -> Indexer: search(q_0, top_k)
Indexer --> UI: results_0 (Top-K ảnh + điểm Cosine)
UI -> UI: Lưu q_0, results_0, round=0 vào st.session_state
UI --> User: Hiển thị lưới Top-K kèm checkbox Relevant / Irrelevant
deactivate UI

== Vòng t (t >= 1): Phản hồi tương tác Rocchio ==
loop Người dùng muốn tiếp tục tinh chỉnh
    User -> UI: Tích chọn Relevant / Irrelevant\nvà nhấn "Cập nhật tìm kiếm (Rocchio)"
    activate UI
    UI -> UI: Kiểm tra BR04 (không chọn trùng 2 nhãn cho 1 ảnh)
    UI -> Indexer: get_vector_by_id(id) cho các ảnh Relevant & Irrelevant
    Indexer --> UI: relevant_vecs, irrelevant_vecs
    UI -> Rocchio: rocchio_update(q_prev, relevant_vecs, irrelevant_vecs, alpha, beta, gamma)
    activate Rocchio
    Rocchio -> Rocchio: Tính q_new = alpha*q + (beta/|Dr|)*sum(Dr) - (gamma/|Dnr|)*sum(Dnr)\nvà chuẩn hóa L2
    Rocchio --> UI: q_new (2302, float32, L2)
    deactivate Rocchio
    UI -> Indexer: search(q_new, top_k)
    Indexer --> UI: results_new (Top-K xếp hạng mới)
    UI -> UI: Cập nhật q_new, results_new, round += 1 trong st.session_state
    UI --> User: Hiển thị lại lưới kết quả đã cải thiện
    deactivate UI
end
@enduml
```

### 4.3. Luồng (c): Đánh giá Hệ thống (`evaluation/metrics.py`)
```plantuml
@startuml
title Luồng (c): Đánh giá Hiệu năng & Trực quan hóa Biểu đồ
actor "Người dùng / GV chấm đồ án" as User
participant "app.py\n(Tab Đánh giá)" as UI
participant "evaluation/metrics.py" as Eval
participant "Matplotlib" as Plot

User -> UI: Chuyển sang Tab "Đánh giá hệ thống"\nvà nhập nhãn Ground-Truth, K, tổng ảnh cùng lớp
activate UI
UI -> Eval: precision_at_k(retrieved_labels, query_label, k)
Eval --> UI: Precision@K
UI -> Eval: recall_at_k(retrieved_labels, query_label, total_rel, k)
Eval --> UI: Recall@K
UI -> Eval: average_precision(retrieved_labels, query_label)
Eval --> UI: AP
UI -> Eval: mean_average_precision(all_retrieved, query_labels)
Eval --> UI: mAP
UI -> Eval: evaluate_feedback_rounds(rounds_metrics)
activate Eval
Eval -> Plot: Tạo Figure so sánh Precision@K, Recall@K, mAP qua Vòng 0..N
Plot --> Eval: matplotlib.figure.Figure
Eval --> UI: fig
deactivate Eval
UI --> User: Hiển thị 4 thẻ st.metric, biểu đồ st.pyplot(fig) và bảng tổng hợp
deactivate UI
@enduml
```

---

## 5. Quy tắc Nghiệp vụ (BR01 – BR06)

| Mã BR | Quy tắc nghiệp vụ | Chi tiết áp dụng |
| :--- | :--- | :--- |
| **BR01** | **Chuẩn hóa ảnh đầu vào** | Chỉ chấp nhận định dạng `.jpg`, `.jpeg`, `.png`. Mọi ảnh đều phải chuyển về không gian màu **RGB** và resize về kích thước chuẩn **256 × 256** trước khi trích xuất đặc trưng. |
| **BR02** | **Giới hạn dung lượng & bỏ qua lỗi offline** | Ảnh truy vấn tải lên không vượt quá **10 MB**. Khi lập chỉ mục offline, nếu gặp ảnh hỏng hoặc không đọc được, hệ thống ghi log cảnh báo và bỏ qua ảnh đó thay vì dừng đột ngột toàn bộ tiến trình. |
| **BR03** | **Trọng số đa đặc trưng hợp lệ** | Ba trọng số $(w_{\text{HSV}}, w_{\text{LBP}}, w_{\text{HOG}})$ phải thỏa mãn $w_i \ge 0$ và $w_{\text{HSV}} + w_{\text{LBP}} + w_{\text{HOG}} > 0$. Hệ thống tự động chuẩn hóa về tổng bằng `1.0` trước khi ghép đặc trưng. |
| **BR04** | **Tính loại trừ khi gán phản hồi** | Trong một vòng phản hồi, người dùng phải chọn ít nhất 1 ảnh (*Relevant* hoặc *Irrelevant*) và **không được phép** đánh dấu một ảnh đồng thời vừa *Relevant* vừa *Irrelevant*. |
| **BR05** | **Công thức Rocchio & chuẩn hóa L2** | Tham số mặc định: $\alpha = 1.0$, $\beta = 0.75$, $\gamma = 0.15$. Vector truy vấn mới $\vec{q}_{\text{new}}$ sau khi cập nhật bắt buộc phải chuẩn hóa L2 để đảm bảo tính đồng nhất với độ đo Cosine trên FAISS. |
| **BR06** | **Đồng bộ chỉ mục & quản lý mã nguồn** | Mọi vector đưa vào và truy vấn trên `faiss.IndexFlatIP` phải có cùng kiểu `float32`, chuẩn hóa L2 và số chiều cố định `2302`. Tập dữ liệu lớn (`data/full_dataset/`) và file nhị phân chỉ mục (`*.faiss`, `*.pkl`) phải nằm trong `.gitignore`. |

---

## 6. Yêu cầu Phi chức năng (NFR01 – NFR04)

| Mã NFR | Tiêu chí | Yêu cầu cụ thể |
| :--- | :--- | :--- |
| **NFR01** | **Hiệu năng (Performance)** | Thời gian tìm kiếm Top-K trực tuyến (bao gồm trích xuất đặc trưng ảnh truy vấn và truy vấn FAISS) **< 1.0 giây** trên tập 1.000 – 5.000 ảnh; thời gian cập nhật 1 vòng Rocchio **< 0.5 giây**. |
| **NFR02** | **Độ tin cậy (Reliability)** | Toàn bộ lỗi đầu vào, lỗi thiếu file index hoặc lỗi phản hồi đều được bắt qua `CBIRError` và hiển thị thông báo rõ ràng bằng tiếng Việt trên UI, không để ứng dụng Streamlit bị crash traceback thô. |
| **NFR03** | **Khả năng bảo trì (Maintainability)** | Mã nguồn phân tách rõ 4 tầng, tuân thủ chữ ký hàm chuẩn, đầy đủ Python type hints và docstring; mỗi thành viên phát triển trên nhánh Git riêng và merge qua Pull Request có review từ Tech Lead. |
| **NFR04** | **Tính khả dụng & tương thích (Usability & Portability)** | Giao diện trực quan hoàn toàn bằng tiếng Việt, có sẵn 6 ảnh mẫu để chạy thử ngay mà không cần tải tập dữ liệu lớn; chạy ổn định trên Windows, macOS và Linux với Python ≥ 3.10. |

---

## 7. Điều kiện Nghiệm thu (AC01 – AC06)

| Mã AC | Tiêu chí nghiệm thu | Phương thức kiểm chứng |
| :--- | :--- | :--- |
| **AC01** | **Lập chỉ mục Offline thành công** | Chạy `python -m scripts.build_index` tạo được 2 file `data/index/cbir.faiss` và `data/index/metadata.pkl` có số lượng vector khớp số ảnh hợp lệ trong thư mục đầu vào. |
| **AC02** | **Tìm kiếm Top-K hoạt động chính xác** | Tải ảnh truy vấn JPG/PNG lên `app.py`, thay đổi trọng số HSV/LBP/HOG và Top-K; hệ thống trả về đúng số lượng ảnh Top-K sắp xếp giảm dần theo điểm Cosine trong thời gian < 1 giây. |
| **AC03** | **Kiểm soát lỗi theo chuẩn `core/errors.py`** | Thử tải file sai định dạng, kéo cả 3 trọng số về 0, hoặc tích cả Relevant & Irrelevant cho cùng 1 ảnh: hệ thống chặn thao tác và hiển thị đúng mã lỗi chuẩn (`ERR_INVALID_IMAGE`, `ERR_INVALID_WEIGHT`, `ERR_FEEDBACK_INVALID`). |
| **AC04** | **Vòng lặp Rocchio hoạt động nhiều vòng** | Thực hiện liên tiếp ít nhất 2 vòng phản hồi (Vòng 0 → Vòng 1 → Vòng 2): thứ hạng kết quả thay đổi theo hướng ưu tiên các ảnh tương đồng với nhóm *Relevant* và đẩy xa nhóm *Irrelevant*. |
| **AC05** | **Đánh giá định lượng & biểu đồ hoàn chỉnh** | Tab Đánh giá tính đúng Precision@K, Recall@K, AP, mAP trên tập kiểm thử có nhãn và hiển thị biểu đồ Matplotlib chứng minh xu hướng cải thiện hiệu năng sau các vòng Rocchio. |
| **AC06** | **Tích hợp mã nguồn sạch từ 5 thành viên** | Cả 5 nhánh tính năng được merge đầy đủ vào `main`, không còn `# TODO` chưa hoàn thành ở bản nộp cuối, không commit file rác (`venv/`, `data/full_dataset/`, `*.faiss`, `*.pkl`). |

---

## 8. Sơ đồ Use Case (PlantUML) & Lộ trình Phát triển, Phân công Nhiệm vụ (Nhóm 2 - 65HTTT)

### 8.1. Sơ đồ Use Case (PlantUML)
```plantuml
@startuml
left to right direction
title Sơ đồ Use Case - Hệ thống CBIR Đa Đặc Trưng & Relevance Feedback (Nhóm 2)

actor "Người dùng cuối" as User
actor "Quản trị viên /\nNhà phát triển" as Admin

rectangle "Hệ thống CBIR (Streamlit + FAISS)" {
    usecase "UC01: Lập chỉ mục ảnh Offline\n(HSV + LBP + HOG -> FAISS)" as UC01
    usecase "UC02: Tải lên / Chọn ảnh truy vấn\n(JPG, PNG)" as UC02
    usecase "UC03: Điều chỉnh trọng số đặc trưng\n(HSV, LBP, HOG) & Top-K" as UC03
    usecase "UC04: Tìm kiếm ảnh tương tự Top-K" as UC04
    usecase "UC05: Đánh dấu phản hồi\nRelevant / Irrelevant" as UC05
    usecase "UC06: Cập nhật truy vấn nhiều vòng\n(Thuật toán Rocchio)" as UC06
    usecase "UC07: Xem chỉ số đánh giá\n(Precision@K, Recall@K, mAP) & Biểu đồ" as UC07
    usecase "UC08: Đặt lại phiên tìm kiếm" as UC08
}

Admin --> UC01
Admin --> UC07

User --> UC02
User --> UC03
User --> UC04
User --> UC05
User --> UC06
User --> UC07
User --> UC08

UC04 ..> UC02 : <<include>>
UC04 ..> UC03 : <<include>>
UC06 ..> UC05 : <<include>>
UC06 ..> UC04 : <<extend>>
@enduml
```

### 8.2. Lộ trình phát triển & Phân công nhiệm vụ (Roadmap & Task Allocation)

Toàn bộ các hạng mục nâng cấp của **Đợt 2** và **Đợt 3** được gộp chung vào một bản phát hành duy nhất **`v2.0`**, phát triển song song theo 5 luồng thành viên trên nền tảng **`v1.0`** đã nghiệm thu.

#### Quy ước chung cho cả nhóm (Git & CI)
- **Luồng nhánh:** Mọi tính năng mới đều tách nhánh riêng từ `dev` (`feat/v2-...`), mở Pull Request nhắm vào `dev`. Chỉ khi đủ **5/5 luồng GitHub Actions CI xanh** mới gộp `dev` → `main` và gắn tag phiên bản.
  ```bash
  git checkout dev
  git pull origin dev
  git checkout -b feat/v2-<ten-tinh-nang>
  ```
- **Tương thích ngược:** Không phá vỡ chữ ký các hàm cốt lõi của `v1.0` (chỉ thêm tham số mặc định hoặc thêm hàm/file mới) để bộ **62 unit test** hiện tại luôn PASS.
- **Thư viện Deep Learning:** Tách `torch`, `open-clip-torch`, `timm`, `rembg`... vào file riêng `requirements-dl.txt` và dùng cơ chế nạp động (*lazy/optional import*) để không làm chậm hoặc lỗi CI mặc định.
- **File chỉ mục:** Lưu riêng các file `.faiss` mới (`cbir_hsv.faiss`, `cbir_lbp.faiss`, `cbir_hog.faiss`, `cbir_clip.faiss`, `cbir_dinov2.faiss`) trong `data/index/` (đã nằm trong `.gitignore`).

---

#### Đợt 1 — Phiên bản `v1.0`: Nền tảng CBIR cốt lõi (Đã hoàn thành — 5/5 CI, 62/62 tests)

| STT | Họ và tên | MSSV | Vai trò | Phạm vi công việc & File phụ trách | Trạng thái |
| :-: | :--- | :---: | :--- | :--- | :---: |
| 1 | **Nguyễn Việt Hoàng** | `2351160522` | **Trưởng nhóm / Tech Lead** | Giao diện Streamlit (`app.py`), luồng kiểm thử UI AC03, điều phối kiến trúc, Git workflow (`dev` → `main`) và GitHub Actions CI. | `[x]` Hoàn thành |
| 2 | **Dương Quỳnh Trang** | `2351160559` | Thành viên | Tiền xử lý ảnh, kiểm tra đầu vào & trích xuất đặc trưng màu HSV (`core/image_utils.py`, `core/features/color.py`). | `[x]` Hoàn thành |
| 3 | **Triệu Thị Tuyết Mai** | `2351160535` | Thành viên | Trích xuất đặc trưng kết cấu LBP, hình dạng HOG & hợp nhất đa đặc trưng Early Fusion (`core/features/texture.py`, `core/features/shape.py`, `core/features/fusion.py`). | `[x]` Hoàn thành |
| 4 | **Lê Duy Khánh** | `2351160532` | Thành viên | Lập chỉ mục và tìm kiếm vector với FAISS (`core/indexing/indexer.py`, `scripts/build_index.py`). | `[x]` Hoàn thành |
| 5 | **Bùi Ngọc Tùng Sơn** | `2351160546` | Thành viên | Phản hồi tương tác Rocchio & bộ đánh giá hiệu năng Precision@K, Recall@K, AP, mAP, vẽ biểu đồ (`core/feedback/rocchio.py`, `evaluation/`). | `[x]` Hoàn thành |

---

#### Đợt 2 — Phiên bản `v2.0` (Phần 1): Explainable CBIR, Dynamic Late Fusion, CLIP & Benchmark tự động

| STT | Họ và tên | Nội dung nâng cấp | Phạm vi File | Nhánh Git | Trạng thái |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | **Nguyễn Việt Hoàng** | Giao diện Explainable CBIR (hiển thị biểu đồ màu HSV, ảnh LBP, ảnh HOG cạnh ảnh truy vấn), huy hiệu tăng/giảm hạng Rocchio (`▲ +4`, `▼ -2`), và công tắc chuyển chế độ *Thủ công / Late Fusion / CLIP (Text-to-Image)* trên `app.py`. | `app.py` | `feat/v2-ui-explainable` | `[ ]` Đang/Chưa thực hiện |
| 2 | **Dương Quỳnh Trang** | Thêm tùy chọn Letterbox padding (giữ nguyên tỷ lệ 3:2 / 2:3 của Corel-1K không bị méo khi resize 256×256) và viết hàm xuất ảnh trực quan hóa biểu đồ màu HSV cho giao diện. | `core/image_utils.py`, `core/features/color.py` | `feat/v2-letterbox-hsv-vis` | `[ ]` Đang/Chưa thực hiện |
| 3 | **Triệu Thị Tuyết Mai** | Thêm chế độ Deep Embedding (CLIP / ResNet-50) tách riêng ở file mới (hỗ trợ trích xuất cả ảnh và văn bản) + viết hàm xuất ảnh trực quan hóa LBP/HOG cho giao diện hiển thị. | `core/features/deep.py`, `core/features/texture.py`, `core/features/shape.py` | `feat/v2-deep-clip` | `[ ]` Đang/Chưa thực hiện |
| 4 | **Lê Duy Khánh** | Nâng cấp Dynamic Late Fusion (lưu 3 file chỉ mục FAISS riêng cho HSV, LBP, HOG để kéo slider tính điểm tuyến tính thời gian thực) + thêm tùy chọn chỉ mục xấp xỉ `IndexHNSWFlat` và nạp thêm `cbir_clip.faiss`. | `core/indexing/indexer.py`, `scripts/build_index.py` | `feat/v2-late-fusion-ann` | `[ ]` Đang/Chưa thực hiện |
| 5 | **Bùi Ngọc Tùng Sơn** | Thêm Pseudo-Relevance Feedback (tự chọn Top-K vòng đầu làm Relevant khi bấm nút tự động) + viết script `scripts/run_benchmark.py` chạy tự động 10 lớp Corel-1K để xuất bảng CSV và biểu đồ so sánh (Đơn đặc trưng vs Đa đặc trưng vs Late Fusion vs CLIP). | `core/feedback/rocchio.py`, `scripts/run_benchmark.py` | `feat/v2-prf-benchmark` | `[ ]` Đang/Chưa thực hiện |

---

#### Đợt 3 — Phiên bản `v2.0` (Phần 2): Object-level CBIR, Dynamic Index, Active Learning & API

| STT | Họ và tên | Nội dung nâng cấp | Giá trị / Mục tiêu | Phạm vi File | Nhánh Git | Trạng thái |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | **Nguyễn Việt Hoàng** | Backend REST API + Giao diện nâng cao: tách lõi thành FastAPI (`api/server.py` có Swagger `/docs`), đóng gói Docker Compose; trên `app.py` thêm Crop-to-Search (khoanh vùng vật thể trong ảnh để tìm) và Composed Search (tìm bằng Ảnh + mô tả chữ cùng lúc, ví dụ ảnh xe buýt + `"red"`). | Triển khai dịch vụ chuẩn API/Docker và nâng cấp truy vấn vùng chọn / đa phương thức ảnh + chữ. | `api/server.py`, `Dockerfile`, `docker-compose.yml`, `app.py` | `feat/v2-api-crop-ui` | `[ ]` Chưa thực hiện |
| 2 | **Dương Quỳnh Trang** | Tiền xử lý thông minh & Quản trị chất lượng ảnh: thêm chế độ Tách nền / tự động cắt vật thể chính (GrabCut hoặc `rembg` / YOLOv8-nano) giảm nhiễu nền cho các lớp như `beaches`, `mountains`, `elephants`; viết module Phát hiện ảnh trùng / gần trùng (Near-Duplicate Detection) cảnh báo khi nạp ảnh mới vào kho. | Giảm nhiễu nền cho tìm kiếm object-level và kiểm soát chất lượng dữ liệu, tránh ảnh trùng lặp. | `core/image_utils.py`, `core/dedup.py` | `feat/v2-foreground-dedup` | `[ ]` Chưa thực hiện |
| 3 | **Triệu Thị Tuyết Mai** | Deep Retrieval thế hệ mới & Bản đồ nhiệt giải thích: tích hợp thêm DINOv2 (đối chiếu với CLIP), cài đặt Composed Query (tổ hợp vector ảnh + vector chữ trong không gian CLIP) và tạo Heatmap giải thích (Patch Similarity / Grad-CAM) khoanh vùng phần ảnh quyết định độ tương đồng. | Cải thiện truy xuất ngữ nghĩa/hình thái sâu và giải thích trực quan vùng ảnh quyết định kết quả. | `core/features/deep.py`, `core/features/explain.py` | `feat/v2-dinov2-heatmap` | `[ ]` Chưa thực hiện |
| 4 | **Lê Duy Khánh** | Kho vector động & Tìm kiếm 2 tầng quy mô lớn: nâng cấp `FaissIndexer` hỗ trợ Thêm / Xóa ảnh trực tiếp (Incremental Add/Delete) không cần chạy lại `build_index.py`, thêm lọc theo metadata (lọc theo nhãn/thư mục), bổ sung chỉ mục nén `IndexIVFPQ` và cơ chế Re-ranking 2 tầng (lọc thô ANN → xếp hạng lại chính xác) trên tập ảnh lớn hơn (Corel-10K). | Cập nhật kho ảnh tức thời, tiết kiệm bộ nhớ và mở rộng quy mô tìm kiếm lên Corel-10K. | `core/indexing/indexer.py`, `scripts/build_index.py` | `feat/v2-dynamic-index-rerank` | `[ ]` Chưa thực hiện |
| 5 | **Bùi Ngọc Tùng Sơn** | Phản hồi học chủ động & Không gian trực quan hóa: nâng cấp phản hồi tương tác bằng SVM Active Learning (hoặc Alpha-Query Expansion) xử lý các lớp đa cụm mà Rocchio đơn cực bị yếu; mở rộng `evaluation/` với PR-Curve, Confusion Matrix Top-K và biểu đồ t-SNE / UMAP 2D vẽ các cụm ảnh trong không gian vector. | Xử lý hiệu quả các lớp đa cụm và cung cấp bộ phân tích định lượng, trực quan hóa không gian vector chuyên sâu. | `core/feedback/svm_rf.py`, `evaluation/visualize.py` | `feat/v2-active-svm-tsne` | `[ ]` Chưa thực hiện |
