# Kịch bản Demo & Nghiệm thu — Hệ thống CBIR Đa đặc trưng + Rocchio (Nhóm 2 - 65HTTT)

> Tài liệu hướng dẫn trình diễn hệ thống trước giảng viên / hội đồng, bám sát **Điều kiện nghiệm thu AC01 – AC06**,
> **Quy tắc nghiệp vụ BR01 – BR06** và **Bảng mã lỗi chuẩn (Mục 3.5)** trong `README.md`.
>
> Thời lượng dự kiến: **12 – 15 phút**. Người điều phối: Trưởng nhóm (Nguyễn Việt Hoàng).

---

## 0. Chuẩn bị trước buổi demo (≈ 5 phút, làm trước khi lên trình bày)

```powershell
# 1. Kích hoạt môi trường ảo (Python 3.12)
.\venv\Scripts\Activate.ps1

# 2. Đảm bảo đang ở nhánh main mới nhất
git checkout main
git pull origin main

# 3. Chạy toàn bộ bộ kiểm thử tự động (chỉ dùng unittest có sẵn)
python -m unittest discover -s tests -v

# 4. Tạo 3 file lỗi cho kịch bản AC03 (ghi vào %TEMP%\cbir_ac03_test, không làm bẩn repo)
python tests/make_ac03_bad_files.py
```

Checklist:

- [ ] `data/full_dataset/` đã giải nén Corel-1K theo cấu trúc `data/full_dataset/<ten_lop>/*.jpg`.
- [ ] Đã có `data/index/cbir.faiss` và `data/index/metadata.pkl` (nếu chưa, chạy AC01 ở mục 1).
- [ ] Đã mở sẵn thư mục `%TEMP%\cbir_ac03_test` (gõ `explorer $env:TEMP\cbir_ac03_test`).
- [ ] Trình duyệt mở sẵn, cửa sổ terminal phóng to font.

---

## 1. AC01 — Lập chỉ mục Offline (≈ 2 phút)

**Người trình bày:** Lê Duy Khánh

```powershell
python -m scripts.build_index --dataset data/full_dataset --index-out data/index/cbir.faiss --meta-out data/index/metadata.pkl
```

| Bước | Thao tác | Kết quả kỳ vọng |
| :-: | :--- | :--- |
| 1.1 | Chạy lệnh trên | Terminal in thống kê `total_indexed`, `skipped`. |
| 1.2 | `Get-ChildItem data\index` | Có 2 file `cbir.faiss` và `metadata.pkl`. |
| 1.3 | Giải thích | Số vector = số ảnh hợp lệ; ảnh hỏng bị bỏ qua và tăng `skipped` (**BR02**), không dừng tiến trình. |
| 1.4 | `git status` | Không thấy `*.faiss`, `*.pkl`, `data/full_dataset/` (đã nằm trong `.gitignore` — **BR06**). |

> Phương án dự phòng: nếu không có Corel-1K, dùng `--dataset data/sample_images` (6 ảnh mẫu).

---

## 2. Khởi chạy giao diện (≈ 30 giây)

```powershell
streamlit run app.py
```

- Sidebar → mục **Trạng thái Chỉ mục (Index)** hiển thị khung xanh *"Đã nạp FAISS Index thật … N ảnh"*.
- Nếu hiển thị khung vàng (chế độ dự phòng 6 ảnh mẫu) → bấm **Kiểm tra / Nạp lại Index**.

---

## 3. AC02 — Tìm kiếm Top-K (≈ 2 phút)

**Người trình bày:** Nguyễn Việt Hoàng (UI) + Triệu Thị Tuyết Mai (đặc trưng)

| Bước | Thao tác | Kết quả kỳ vọng |
| :-: | :--- | :--- |
| 3.1 | Bấm **Chọn ngẫu nhiên 1 ảnh từ Corel-1K** | Ảnh truy vấn hiển thị kèm nhãn lớp, nhãn tự điền sang tab Đánh giá. |
| 3.2 | Giữ trọng số mặc định `HSV 0.40 / LBP 0.30 / HOG 0.30`, Top-K = 6 | Sidebar hiển thị trọng số chuẩn hóa (**BR03**). |
| 3.3 | Bấm **Tìm kiếm ảnh tương tự (Vòng 0)** | Lưới 3 cột gồm đúng 6 ảnh, điểm Cosine **giảm dần** từ #1 → #6. |
| 3.4 | Đọc thẻ **Thời gian xử lý** | Giá trị < 1.0 s, nhãn *"Đạt NFR01"*. |
| 3.5 | Đổi trọng số (VD: `HSV 1.0 / LBP 0 / HOG 0`) và Top-K = 9, tìm lại | Thứ hạng thay đổi theo trọng số, trả về đúng 9 ảnh. |
| 3.6 | Tải lên 1 ảnh `.PNG`/`.JPG` (đuôi viết hoa) từ máy | Chấp nhận ảnh (**BR01** không phân biệt hoa/thường). |

---

## 4. AC03 — Kiểm soát lỗi theo `core/errors.py` (≈ 3 phút)

**Người trình bày:** Dương Quỳnh Trang (mã lỗi) + Nguyễn Việt Hoàng (UI)

File lỗi đã tạo ở bước 0 nằm tại `%TEMP%\cbir_ac03_test`.

| # | Thao tác | Kết quả kỳ vọng | Test tự động tương ứng |
| :-: | :--- | :--- | :--- |
| 4.1 | Kéo thả `wrong_format.txt` vào ô tải ảnh | Ô tải lên của Streamlit từ chối ngay (bộ lọc `type=["jpg","jpeg","png"]`). Ở tầng lõi, `validate_image_file` ném `ERR_INVALID_IMAGE`. | `test_trang_utils_color.TestValidateImageFile.test_txt_file_path_raises_invalid_image` |
| 4.2 | Tải `corrupt_image.jpg` rồi bấm **Tìm kiếm (Vòng 0)** | Hộp đỏ `Lỗi [ERR_INVALID_IMAGE]: …`, không có kết quả mới. | `test_corrupt_bytes_raise_invalid_image` |
| 4.3 | Tải `oversize_11mb.png` rồi bấm **Tìm kiếm (Vòng 0)** | Hộp đỏ `Lỗi [ERR_IMAGE_TOO_LARGE]: …` (**BR02**). | `test_oversize_bytes_raise_image_too_large` |
| 4.4 | Kéo cả 3 slider trọng số về `0.00` | Sidebar hiển thị khung đỏ `ERR_INVALID_WEIGHT: …`; bấm tìm kiếm cũng bị chặn (**BR03**). | `test_ui_ac03.TestUiAC03.test_all_weights_zero_shows_err_invalid_weight` |
| 4.5 | Trả trọng số về mặc định, tìm kiếm Vòng 0, rồi tích **cả** *Relevant* và *Irrelevant* cho ảnh #1, bấm **Cập nhật tìm kiếm (Rocchio)** | Hộp đỏ `Lỗi [ERR_FEEDBACK_INVALID]: …`; lưới kết quả và số vòng **giữ nguyên** (**BR04**). | `test_ui_ac03.TestUiAC03.test_conflicting_feedback_shows_err_feedback_invalid_and_keeps_results` |
| 4.6 | Bỏ tích tất cả, bấm **Cập nhật tìm kiếm (Rocchio)** | Hộp đỏ `Lỗi [ERR_FEEDBACK_INVALID]` (chưa chọn ảnh nào). | `test_son_rocchio_eval.TestRocchioUpdate.test_empty_feedback_raises` |

> [!NOTE]
> Bước 4.2 và 4.3 chỉ hiển thị đúng mã lỗi khi PR `feature/color-utils` (Trang) đã cài đặt xong
> `validate_image_file` / `load_and_preprocess_image` thật. Với bản mock hiện tại, ứng dụng chưa chặn được.

Sau buổi demo, dọn file lỗi:

```powershell
python tests/make_ac03_bad_files.py --clean
```

---

## 5. AC04 — Rocchio nhiều vòng (≈ 2 phút)

**Người trình bày:** Bùi Ngọc Tùng Sơn

| Bước | Thao tác | Kết quả kỳ vọng |
| :-: | :--- | :--- |
| 5.1 | Từ kết quả Vòng 0, tích *Relevant* cho các ảnh **cùng lớp** với ảnh truy vấn, *Irrelevant* cho 1–2 ảnh khác lớp | Dòng *"Đang chọn: X Relevant, Y Irrelevant"* cập nhật đúng. |
| 5.2 | Bấm **Cập nhật tìm kiếm (Rocchio)** | Tiêu đề chuyển sang *Vòng phản hồi: 1*, thứ hạng thay đổi; thời gian < 0.5 s (**NFR01**). |
| 5.3 | Lặp lại thao tác 5.1 – 5.2 | Lên *Vòng 2*; số ảnh cùng lớp trong Top-K tăng, ảnh Irrelevant bị đẩy xuống/biến mất. |
| 5.4 | Giải thích công thức | $q_{new} = \alpha q + \frac{\beta}{|D_r|}\sum D_r - \frac{\gamma}{|D_{nr}|}\sum D_{nr}$, mặc định α = 1.0, β = 0.75, γ = 0.15, sau đó chuẩn hóa L2 (**BR05**). |

---

## 6. AC05 — Đánh giá định lượng & biểu đồ (≈ 2 phút)

| Bước | Thao tác | Kết quả kỳ vọng |
| :-: | :--- | :--- |
| 6.1 | Chuyển sang tab **Đánh giá hệ thống** | 4 thẻ `Precision@K`, `Recall@K`, `AP`, `mAP` hiển thị giá trị trong `[0, 1]`. |
| 6.2 | Kiểm tra bảng *Theo dõi tiến triển các vòng Rocchio* | Có các dòng Vòng 0, 1, 2 với thời gian, số Relevant/Irrelevant, P@K, R@K, AP. |
| 6.3 | Quan sát biểu đồ Matplotlib | Đường Precision/Recall/mAP có xu hướng tăng qua các vòng. |
| 6.4 | Minh họa công thức bằng ví dụ test | `["cat","dog","cat","bird"]`, nhãn `cat`, K = 4, tổng ảnh cùng lớp = 4 → **P@4 = 0.5**, **R@4 = 0.5**, **AP = 5/6 ≈ 0.833**. |

---

## 7. AC06 — Tích hợp mã nguồn sạch (≈ 1 phút)

```powershell
git log --oneline --graph -15     # Thấy các PR merge từ 5 nhánh tính năng
git status                        # Working tree clean, không có venv/, *.faiss, *.pkl
Select-String -Path core\*.py,core\*\*.py,evaluation\*.py -Pattern "TODO"   # Bản nộp cuối: không còn kết quả
python -m unittest discover -s tests -v                                       # Bản nộp cuối: OK
```

---

## 8. Bản đồ test tự động ↔ yêu cầu

| File test | Thành viên / Module | Yêu cầu bao phủ |
| :--- | :--- | :--- |
| `tests/test_trang_utils_color.py` | Dương Quỳnh Trang — `core/image_utils.py`, `core/features/color.py` | FR03, BR01, BR02, `ERR_INVALID_IMAGE`, `ERR_IMAGE_TOO_LARGE`, `ERR_FEATURE_EXTRACTION` |
| `tests/test_mai_texture_shape_fusion.py` | Triệu Thị Tuyết Mai — `texture.py`, `shape.py`, `fusion.py` | FR04, BR03, BR06, `ERR_INVALID_WEIGHT`, `ERR_FEATURE_EXTRACTION` |
| `tests/test_khanh_indexing.py` | Lê Duy Khánh — `core/indexing/indexer.py` | FR01, FR05, BR06, `ERR_INDEX_NOT_FOUND`, `ERR_INDEX_DIMENSION_MISMATCH` |
| `tests/test_son_rocchio_eval.py` | Bùi Ngọc Tùng Sơn — `rocchio.py`, `metrics.py` | FR08, FR09, FR10, BR04, BR05, `ERR_FEEDBACK_INVALID`, `ERR_EVALUATION_DATA` |
| `tests/test_ui_ac03.py` | Nguyễn Việt Hoàng — `app.py` | AC03 (trọng số = 0, phản hồi trùng nhãn) |
| `tests/make_ac03_bad_files.py` | Tiện ích kiểm thử tay | AC03 (file sai định dạng, ảnh hỏng, ảnh > 10MB) |

Chạy riêng từng nhóm khi review PR:

```powershell
python -m unittest discover -s tests -p "test_trang_*.py" -v
python -m unittest discover -s tests -p "test_mai_*.py" -v
python -m unittest discover -s tests -p "test_khanh_*.py" -v
python -m unittest discover -s tests -p "test_son_*.py" -v
python -m unittest discover -s tests -p "test_ui_*.py" -v
```

---

## 9. Phương án xử lý sự cố khi demo

| Sự cố | Cách xử lý nhanh |
| :--- | :--- |
| Sidebar báo khung vàng (chưa có index) | Chạy lại AC01 hoặc bấm **Kiểm tra / Nạp lại Index**; tạm demo bằng 6 ảnh mẫu. |
| `ERR_INDEX_DIMENSION_MISMATCH` khi nạp index | Index cũ được build với cấu hình đặc trưng khác → chạy lại `scripts.build_index`. |
| Thời gian tìm kiếm > 1 s lần đầu | Lần đầu nạp thư viện (FAISS, scikit-image) chậm; bấm tìm kiếm lại lần 2 để đo đúng. |
| Kết quả cũ còn sót | Bấm **Làm mới phiên tìm kiếm** ở cuối sidebar. |
