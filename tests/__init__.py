"""Bộ kiểm thử tự động (unittest) cho hệ thống CBIR - Nhóm 2 (65HTTT).

Chạy toàn bộ:
    python -m unittest discover -s tests -v

Chỉ dùng thư viện chuẩn `unittest` + các gói đã có trong `requirements.txt`.
Mọi file tạm (ảnh lỗi, `.faiss`, `.pkl`) đều được tạo trong `tempfile.TemporaryDirectory()`
và tự dọn sau khi chạy, không làm bẩn Git repo.
"""
