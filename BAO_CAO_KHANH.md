# Báo cáo công việc: Lập chỉ mục và tìm kiếm FAISS

## Thông tin thành viên

- **Họ và tên:** Lê Duy Khánh
- **MSSV:** `2351160532`
- **Đề tài:** Hệ thống CBIR đa đặc trưng và phản hồi tương tác
- **Phạm vi được giao:** Lập chỉ mục, tìm kiếm vector FAISS và script lập chỉ mục offline.
- **Nhánh làm việc:** `khanh-65httt`

## 1. Mục tiêu

Xây dựng luồng chuyển các vector đặc trưng ảnh thành một index có thể lưu trữ và nạp lại, đồng thời cho phép tìm ảnh gần nhất theo vector truy vấn. Hệ thống lưu metadata song song với index để ánh xạ kết quả FAISS về ảnh và nhãn ban đầu.

Theo hợp đồng của dự án, mỗi vector có `2302` chiều, kiểu `float32`, được chuẩn hóa L2. Index sử dụng `faiss.IndexFlatIP`; với vector đã chuẩn hóa, inner product tương ứng cosine similarity.

## 2. Tệp phụ trách

| Tệp | Trách nhiệm |
| --- | --- |
| `core/indexing/indexer.py` | Xây dựng, lưu, nạp, truy vấn index FAISS; ánh xạ kết quả và phục hồi vector theo `image_id`. |
| `scripts/build_index.py` | Quét thư mục dữ liệu, trích xuất vector, tạo metadata và gọi indexer để lưu index offline. |

## 3. Thiết kế và xử lý

### 3.1. `FaissIndexer`

#### Khởi tạo

`FaissIndexer(dimension=FUSED_DIM)` mặc định dùng số chiều đặc trưng ghép của dự án. Số chiều được lưu trong instance để dùng thống nhất khi xây dựng, nạp và truy vấn index.

#### Xây dựng index

`build_index(vectors, metadata)` thực hiện các bước:

1. Kiểm tra đầu vào là ma trận 2 chiều, có đúng số cột bằng `dimension`, và số metadata khớp với số vector.
2. Từ chối ma trận có `NaN` hoặc giá trị vô cực.
3. Chuyển ma trận sang dạng C-contiguous `float32`, chuẩn hóa từng hàng theo L2. Vector zero được giữ nguyên để tránh chia cho 0.
4. Kiểm tra mỗi metadata có `image_path` và `label`; chuẩn hóa `image_id` thành số nguyên và từ chối ID trùng.
5. Tạo `faiss.IndexFlatIP(dimension)` và thêm các vector vào index.

Metadata được lưu theo đúng thứ tự hàng FAISS. ID không có sẵn sẽ nhận giá trị bằng vị trí hàng.

#### Tìm kiếm

`search(query_vector, top_k)` kiểm tra shape, giá trị hữu hạn và `top_k` dương; chuẩn hóa truy vấn L2 rồi gọi FAISS để lấy điểm và vị trí hàng. Số kết quả thực tế không vượt quá số vector trong index. Mỗi vị trí được ánh xạ về metadata và trả thành:

```text
{
  "image_id": int,
  "image_path": str,
  "label": str,
  "score": float
}
```

Điểm được giới hạn trong `[-1.0, 1.0]` để tránh sai số dấu phẩy động tạo giá trị hơi vượt miền cosine similarity.

#### Lưu và nạp

- `save_index(index_path, metadata_path)` tạo thư mục cha nếu cần, ghi index bằng `faiss.write_index` và tuần tự hóa metadata bằng `pickle`.
- `load_index(index_path, metadata_path)` kiểm tra hai file tồn tại, sau đó đọc index và metadata.
- Khi nạp, hệ thống xác nhận số chiều, metric là inner product, số metadata bằng số vector, các trường bắt buộc tồn tại và `image_id` không trùng.
- Lỗi thiếu file dùng `IndexNotFoundError`; lỗi lệch chiều dùng `IndexDimensionMismatchError`; lỗi dữ liệu hoặc đọc/ghi được báo qua `CBIRError`.

#### Phục vụ phản hồi Rocchio

`get_vector_by_id(image_id)` tìm hàng metadata tương ứng rồi gọi `index.reconstruct(row)` để trả lại vector đã lưu. Hàm này giúp tầng phản hồi lấy vector của ảnh Relevant/Irrelevant. `get_total_images()` trả số vector trong index.

Khi chưa có index thật, lớp vẫn giữ fallback danh mục ảnh mẫu và kết quả mock để giao diện có thể mở. Chế độ này không thay cho tìm kiếm FAISS thật.

### 3.2. Script lập chỉ mục offline

`build_offline_index(dataset_dir, index_path, metadata_path, weights)`:

1. Xác nhận thư mục dữ liệu tồn tại và chuẩn hóa bộ trọng số.
2. Quét đệ quy các file JPG/JPEG/PNG theo thứ tự ổn định.
3. Với từng ảnh, gọi `load_and_preprocess_image()` và `extract_all_features()`.
4. Nếu các module ảnh ném `CBIRError`, ghi cảnh báo, tăng `skipped` và tiếp tục ảnh sau.
5. Gán `image_id` liên tiếp cho ảnh được lập chỉ mục. Nếu ảnh ở thư mục lớp con thì dùng tên thư mục đó làm `label`; ảnh nằm trực tiếp trong dataset root dùng phần cuối tên file sau dấu gạch dưới.
6. Ghép vector thành ma trận `float32`, gọi `build_index()` và lưu index/metadata.
7. Nếu không có ảnh hợp lệ, vẫn tạo và lưu index rỗng đúng chiều.

Kết quả hàm trả về số ảnh thành công, số ảnh bỏ qua và đường dẫn hai file đầu ra.

## 4. Cách chạy

### Cài thư viện

Nếu chưa cài dependency:

```powershell
python -m pip install -r requirements.txt
```

### Lập chỉ mục ảnh mẫu

```powershell
python -m scripts.build_index `
  --dataset data/sample_images `
  --index-out data/index/cbir.faiss `
  --meta-out data/index/metadata.pkl
```

Kết quả kiểm thử: `total_indexed: 6`, `skipped: 0`.

### Lập chỉ mục Corel-1K

```powershell
python -m scripts.build_index `
  --dataset data/full_dataset/Corel-1K `
  --index-out data/index/cbir.faiss `
  --meta-out data/index/metadata.pkl
```

Lệnh này ghi đè index mẫu ở hai đường dẫn mặc định. Để giữ riêng index thử nghiệm:

```powershell
python -m scripts.build_index `
  --dataset data/full_dataset/Corel-1K `
  --index-out data/index/corel-1k.faiss `
  --meta-out data/index/corel-1k-metadata.pkl
```

Các file `.faiss` và `.pkl` trong `data/index/` được Git ignore; cần tạo lại trên máy khác.

### Kiểm tra trên Streamlit

Sau khi tạo index tại `data/index/cbir.faiss` và `data/index/metadata.pkl`, chạy:

```powershell
python -m streamlit run app.py
```

Ở sidebar, xác nhận `Chế độ chỉ mục: FAISS Index (Thực tế)` và đúng số lượng ảnh, sau đó chọn ảnh truy vấn và nhấn nút tìm kiếm. Nếu index được tạo sau khi app đã mở, khởi động lại app để session nạp file mới.

## 5. Kiểm thử và kết quả

| Kiểm thử | Kết quả |
| --- | --- |
| Tìm kiếm bằng vector thử nghiệm 3 chiều | Vector gần nhất được xếp hạng đầu; điểm khớp vector đơn vị bằng `1.0`. |
| Lưu/nạp lại index | Index và metadata được khôi phục; tìm kiếm, số lượng ảnh và `get_vector_by_id()` hoạt động sau khi nạp. |
| Index ảnh mẫu | Lập chỉ mục thành công 6 ảnh, bỏ qua 0 ảnh; nạp lại và truy vấn được 6 kết quả. |
| Corel-1K | Lập chỉ mục thành công 1.000 ảnh, bỏ qua 0 ảnh; 10 nhãn (`africans`, `beaches`, `buildings`, `buses`, `dinosaurs`, `elephants`, `flowers`, `food`, `horses`, `mountains`), mỗi nhãn 100 ảnh. |
| Dataset rỗng | Tạo/nạp được index rỗng; truy vấn trả danh sách rỗng. |
| Đầu vào lỗi | Vector sai chiều, chứa `NaN`, hoặc thiếu file index bị từ chối bằng ngoại lệ chuẩn. |
| Kiểm tra tĩnh | Pylance không báo diagnostic trên hai module phụ trách; `git diff --check` đạt. |

## 6. Giới hạn và lưu ý

- `core/image_utils.py` và các module trích xuất/ghép đặc trưng hiện còn mock. Vì vậy, kết quả lập index 1.000 ảnh xác nhận được pipeline FAISS, metadata, nhãn và lưu/nạp; chưa chứng minh được hệ thống phân biệt nội dung ảnh thật. Các vector hiện tại có thể giống nhau và tạo điểm số hòa.
- Script bỏ qua lỗi nghiệp vụ được các module upstream báo dưới dạng `CBIRError`. Việc nhận diện thực tế ảnh hỏng phụ thuộc vào phần triển khai tiền xử lý ảnh.
- `IndexFlatIP` tìm kiếm chính xác bằng cách so sánh truy vấn với toàn bộ vector; chưa có benchmark hiệu năng NFR01 trên máy đích.
- Thông báo CLI dùng ký tự ASCII để tránh lỗi encoding trên Windows PowerShell dùng code page không hỗ trợ tiếng Việt.
