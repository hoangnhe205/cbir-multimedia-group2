# Báo cáo phần công việc - Lê Duy Khánh

**Đề tài:** Hệ thống CBIR đa đặc trưng và phản hồi tương tác
**Thành viên:** Lê Duy Khánh (`2351160532`)
**Phạm vi:** Lập chỉ mục và tìm kiếm vector FAISS; xây dựng script lập chỉ mục offline.

## 1. Các tệp thực hiện

- `core/indexing/indexer.py`
- `scripts/build_index.py`

## 2. Nội dung đã triển khai

### `core/indexing/indexer.py`

- Xây dựng chỉ mục `faiss.IndexFlatIP` từ ma trận vector `float32`.
- Chuẩn hóa vector theo L2 trước khi đưa vào chỉ mục; kiểm tra số chiều, giá trị không hợp lệ và tính khớp giữa số vector với số metadata.
- Tìm kiếm Top-K theo inner product trên vector đã chuẩn hóa, tương đương cosine similarity; trả kết quả theo cấu trúc `image_id`, `image_path`, `label`, `score`.
- Lưu và nạp file chỉ mục `.faiss` cùng metadata `.pkl`; tạo thư mục đầu ra nếu chưa tồn tại.
- Kiểm tra chiều chỉ mục, kiểu metric, số lượng metadata và mã định danh ảnh khi nạp dữ liệu.
- Cung cấp vector gốc qua `get_vector_by_id()` để dùng cho phản hồi Rocchio, cùng số lượng ảnh qua `get_total_images()`.
- Giữ chế độ danh mục ảnh mẫu khi chưa có index để giao diện hiện tại vẫn có thể chạy thử.

### `scripts/build_index.py`

- Quét đệ quy thư mục dữ liệu, chỉ xử lý JPG/JPEG/PNG.
- Tiền xử lý và trích xuất vector cho từng ảnh; lấy nhãn từ thư mục cha hoặc tên file.
- Bỏ qua ảnh phát sinh `CBIRError`, ghi cảnh báo và tăng bộ đếm `skipped`.
- Xây dựng rồi lưu index và metadata; hỗ trợ cả trường hợp thư mục không có ảnh hợp lệ.
- Hỗ trợ tham số CLI cho thư mục dữ liệu, đường dẫn đầu ra và bộ trọng số.

## 3. Cách chạy

Từ PowerShell tại thư mục dự án:

```powershell
python -m scripts.build_index `
  --dataset data/sample_images `
  --index-out data/index/cbir.faiss `
  --meta-out data/index/metadata.pkl
```

Kết quả kiểm thử với tập ảnh mẫu:

```text
total_indexed: 6
skipped: 0
```

Hai tệp index được tạo tại `data/index/cbir.faiss` và `data/index/metadata.pkl`. Có thể mở giao diện bằng:

```powershell
python -m streamlit run app.py
```

## 4. Kiểm thử đã thực hiện

- Tạo index FAISS từ vector thử nghiệm và xác nhận kết quả Top-K được xếp hạng đúng.
- Lưu index/metadata rồi nạp lại; xác nhận tìm kiếm, số ảnh và khôi phục vector theo `image_id`.
- Chạy pipeline lập chỉ mục offline trên sáu ảnh mẫu và truy vấn index sau khi nạp lại.
- Kiểm tra index rỗng, vector sai số chiều, vector chứa NaN và trường hợp thiếu file index.
- Kiểm tra Pylance trên hai tệp phụ trách: không có diagnostic; `git diff --check` không báo lỗi.

## 5. Giới hạn và lưu ý tích hợp

Các module tiền xử lý và trích xuất/ghép đặc trưng như `core/image_utils.py` và `core/features/fusion.py` hiện vẫn có phần mock. Vì vậy, pipeline hiện xác nhận được việc quét ảnh, tạo/lưu/nạp index FAISS và truy vấn dữ liệu, nhưng độ tương đồng nội dung thực tế chỉ có thể đánh giá sau khi các module đó được hoàn thiện.

Các tệp index `.faiss` và `.pkl` được tạo trong `data/index/` và đã được cấu hình loại trừ khỏi Git.
