# BÁO CÁO CÔNG VIỆC: TRÍCH XUẤT VÀ KẾT HỢP ĐẶC TRƯNG ẢNH LBP, HOG VÀ WEIGHTED FEATURE FUSION

## Thông tin thành viên

- **Họ và tên:** Triệu Thị Tuyết Mai
- **MSSV:** 2351160535
- **Đề tài:** Hệ thống CBIR đa đặc trưng và phản hồi tương tác
- **Phạm vi được giao:** Trích xuất đặc trưng kết cấu LBP, đặc trưng hình dạng HOG và kết hợp đặc trưng ảnh bằng Weighted Feature Fusion.
- **Nhánh làm việc:** `mai-65httt`

## 1. Mục tiêu

Xây dựng các phương pháp trích xuất và kết hợp đặc trưng ảnh nhằm cung cấp vector biểu diễn nội dung ảnh cho hệ thống tìm kiếm ảnh dựa trên nội dung (CBIR).

Phần công việc tập trung vào ba loại đặc trưng:

- **LBP (Local Binary Patterns):** Mô tả kết cấu bề mặt ảnh.
- **HOG (Histogram of Oriented Gradients):** Mô tả hình dạng, đường biên và hướng gradient.
- **Weighted Feature Fusion:** Kết hợp đặc trưng màu HSV, kết cấu LBP và hình dạng HOG thành một vector thống nhất.

Theo hợp đồng dữ liệu của dự án, vector đặc trưng kết hợp có 2302 chiều, kiểu `float32` và được chuẩn hóa L2 để phục vụ các bước lập chỉ mục và tìm kiếm ảnh tương tự.

## 2. Tệp phụ trách

| Tệp | Trách nhiệm |
|---|---|
| `core/features/texture.py` | Trích xuất đặc trưng kết cấu ảnh bằng thuật toán LBP. |
| `core/features/shape.py` | Trích xuất đặc trưng hình dạng ảnh bằng thuật toán HOG. |
| `core/features/fusion.py` | Kiểm tra trọng số, chuẩn hóa và kết hợp HSV, LBP, HOG thành vector đặc trưng chung. |
| `tests/test_mai_texture_shape_fusion.py` | Kiểm thử các chức năng LBP, HOG và Feature Fusion do Mai phụ trách. |

## 3. Thiết kế và xử lý

### 3.1. Trích xuất đặc trưng LBP

LBP (Local Binary Patterns) là phương pháp mô tả kết cấu ảnh dựa trên sự so sánh giá trị điểm ảnh trung tâm với các điểm ảnh lân cận.

Hàm trích xuất đặc trưng LBP thực hiện các bước:

1. Kiểm tra ảnh đầu vào là mảng NumPy có đúng 3 kênh RGB.
2. Kiểm tra kích thước ảnh, kiểu dữ liệu và các giá trị hữu hạn.
3. Chuyển ảnh RGB sang ảnh xám bằng `rgb2gray`.
4. Chuyển ảnh về kiểu `uint8`.
5. Sử dụng `local_binary_pattern()` của scikit-image với phương pháp `uniform`.
6. Tính histogram phân bố các giá trị LBP.
7. Chuẩn hóa histogram bằng L2.
8. Trả về vector đặc trưng một chiều kiểu `float32`.

Cấu hình mặc định sử dụng 24 điểm lân cận và bán kính 3. Với phương pháp Uniform, histogram có 26 chiều.

**Ý nghĩa:** LBP giúp hệ thống nhận biết sự khác biệt về kết cấu bề mặt, chẳng hạn như vùng trơn, vùng có sọc, chấm hoặc dạng ô bàn cờ.

### 3.2. Trích xuất đặc trưng HOG

HOG (Histogram of Oriented Gradients) là phương pháp mô tả hình dạng dựa trên hướng và độ lớn gradient của ảnh.

Hàm trích xuất đặc trưng HOG thực hiện:

1. Kiểm tra ảnh đầu vào có đúng định dạng RGB.
2. Kiểm tra kích thước, kiểu dữ liệu và giá trị ảnh hợp lệ.
3. Chuyển ảnh RGB sang ảnh xám.
4. Tính toán gradient theo các hướng khác nhau.
5. Chia ảnh thành các cell để xây dựng histogram hướng gradient.
6. Chuẩn hóa các block bằng phương pháp `L2-Hys`.
7. Chuyển vector kết quả sang kiểu `float32`.
8. Chuẩn hóa vector đặc trưng bằng L2 trước khi trả về.

Với cấu hình mặc định gồm 9 hướng gradient, `pixels_per_cell=(8, 8)` và `cells_per_block=(2, 2)`, ảnh kích thước 256 × 256 tạo ra vector HOG có 1764 chiều.

**Ý nghĩa:** HOG giúp mô tả cấu trúc hình dạng, đường biên và hướng cạnh của đối tượng, hỗ trợ phân biệt những ảnh có hình dạng khác nhau.

### 3.3. Kết hợp đặc trưng bằng Weighted Feature Fusion

Sau khi có các vector đặc trưng thành phần, em xây dựng phương pháp kết hợp ba loại thông tin:

- HSV: đặc trưng màu sắc.
- LBP: đặc trưng kết cấu.
- HOG: đặc trưng hình dạng.

Trọng số mặc định:

| Loại đặc trưng | Trọng số |
|---|---:|
| HSV | 0.4 |
| LBP | 0.3 |
| HOG | 0.3 |
| **Tổng** | **1.0** |

Quá trình kết hợp thực hiện:

1. Kiểm tra đầu vào có đúng ba trọng số.
2. Kiểm tra trọng số là số hữu hạn, không âm và tổng lớn hơn 0.
3. Chuẩn hóa trọng số để tổng bằng 1.
4. Kiểm tra kích thước, kiểu dữ liệu và tính hợp lệ của từng vector.
5. Chuẩn hóa L2 từng vector thành phần.
6. Nhân từng vector với căn bậc hai của trọng số tương ứng.
7. Nối các vector thành một vector duy nhất.
8. Chuẩn hóa L2 vector kết quả.

Công thức:

F = L2Normalize([√w₁ × HSV; √w₂ × LBP; √w₃ × HOG])

Trong đó:

- F là vector đặc trưng kết hợp.
- w₁, w₂, w₃ là trọng số của HSV, LBP và HOG.
- L2Normalize là phép chuẩn hóa L2.
- Dấu chấm phẩy biểu thị phép nối vector.

Với kích thước các vector thành phần trong dự án:

- HSV: 512 chiều.
- LBP: 26 chiều.
- HOG: 1764 chiều.

Tổng số chiều:

512 + 26 + 1764 = 2302 chiều.

Hàm `extract_all_features()` thực hiện toàn bộ quy trình trích xuất HSV, LBP, HOG và kết hợp thành vector đặc trưng cuối cùng.

**Ý nghĩa:** Việc kết hợp nhiều loại đặc trưng giúp hệ thống biểu diễn ảnh toàn diện hơn, tận dụng đồng thời thông tin màu sắc, kết cấu và hình dạng.

## 4. Cách chạy

### Chạy kiểm thử riêng phần Mai

Tại thư mục gốc dự án, kích hoạt môi trường `.venv` rồi chạy:

```powershell
python -m unittest tests.test_mai_texture_shape_fusion -v
```

Kết quả: 15 test được thực thi và đều đạt yêu cầu.

### Chạy toàn bộ kiểm thử dự án

```powershell
python -m unittest discover -s tests -v
```

Lệnh này thực hiện kiểm thử các module của toàn bộ nhóm, bao gồm lập chỉ mục FAISS, trích xuất đặc trưng, phản hồi Rocchio, xử lý màu và giao diện.

## 5. Kiểm thử và kết quả

| Kiểm thử | Nội dung | Kết quả |
|---|---|---|
| LBP – Output shape | Kiểm tra kích thước vector đầu ra. | Đạt |
| LBP – Dtype và L2 | Kiểm tra kiểu `float32` và chuẩn hóa L2. | Đạt |
| LBP – Texture difference | Kiểm tra ảnh phẳng và ảnh dạng ô bàn cờ tạo đặc trưng khác nhau. | Đạt |
| LBP – Invalid input | Kiểm tra ảnh sai kích thước. | Đạt |
| HOG – Output shape | Kiểm tra kích thước vector đầu ra. | Đạt |
| HOG – Dtype và L2 | Kiểm tra kiểu `float32` và chuẩn hóa L2. | Đạt |
| HOG – Shape difference | Kiểm tra ảnh sọc ngang và sọc dọc tạo đặc trưng khác nhau. | Đạt |
| HOG – Invalid input | Kiểm tra ảnh sai kích thước. | Đạt |
| Fusion – Output | Kiểm tra vector kết hợp có đúng kích thước và chuẩn hóa. | Đạt |
| Fusion – Weight validation | Kiểm tra trọng số không hợp lệ. | Đạt |
| Fusion – Dimension mismatch | Kiểm tra vector thành phần sai chiều. | Đạt |
| Fusion – Weight effect | Kiểm tra thay đổi trọng số làm thay đổi vector kết hợp. | Đạt |
| Validate weights | Kiểm tra trọng số mặc định và khả năng chuẩn hóa trọng số. | Đạt |

**Kết quả tổng hợp:**

- Số test riêng phần Mai: 15.
- Số test đạt: 15.
- Số test thất bại: 0.


## 6. Giới hạn và lưu ý

- Chất lượng vector LBP phụ thuộc vào cấu hình số điểm lân cận và bán kính được lựa chọn.
- HOG phụ thuộc vào số hướng gradient, kích thước cell và block.
- Trọng số HSV, LBP và HOG hiện được thiết lập mặc định là 0.4, 0.3 và 0.3; đây là cấu hình của dự án, chưa phải kết quả tối ưu được chứng minh bằng thực nghiệm.
- Chất lượng tìm kiếm ảnh cuối cùng còn phụ thuộc vào module HSV, tiền xử lý ảnh, dữ liệu lập chỉ mục và thuật toán tìm kiếm.
- Kết quả 15/15 test xác nhận các chức năng thuộc phạm vi phụ trách đáp ứng những trường hợp kiểm thử đã xây dựng, chưa đồng nghĩa toàn bộ hệ thống CBIR đã hoàn thiện.

