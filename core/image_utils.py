"""Module tiền xử lý ảnh chuẩn hóa đầu vào cho hệ thống CBIR.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np

from core.errors import ImageSizeLimitError, InvalidImageError

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
IMAGE_SIZE: Tuple[int, int] = (256, 256)
MAX_FILE_SIZE_MB: int = 10


def validate_image_file(
    source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
) -> bool:
    """Kiểm tra tính hợp lệ của file ảnh (định dạng JPG/PNG và dung lượng <= 10MB).

    Args:
        source: Đường dẫn file, chuỗi bytes, hoặc file-like object (VD: UploadedFile).
        filename: Tên file gốc để kiểm tra phần mở rộng khi `source` là bytes/BinaryIO.

    Returns:
        True nếu file ảnh hợp lệ theo quy tắc BR01 và BR02.

    Raises:
        InvalidImageError: Nếu file không tồn tại, rỗng hoặc sai định dạng (không thuộc JPG/PNG).
        ImageSizeLimitError: Nếu dung lượng file vượt quá `MAX_FILE_SIZE_MB` (10MB).
    """
    # TODO: Dương Quỳnh Trang (2351160559) cài đặt logic kiểm tra tồn tại file,
    # phần mở rộng (.jpg, .jpeg, .png), magic bytes / Pillow verify() và giới hạn 10MB.
    if source is None:
        raise InvalidImageError("Nguồn ảnh đầu vào bị rỗng.")

    if filename is not None:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise InvalidImageError(
                f"Định dạng '{ext}' không được hỗ trợ. Chỉ chấp nhận JPG/JPEG và PNG."
            )

    return True


def load_and_preprocess_image(
    source: Union[str, Path, bytes, BinaryIO],
    target_size: Tuple[int, int] = IMAGE_SIZE,
    filename: Optional[str] = None,
) -> np.ndarray:
    """Đọc ảnh từ đường dẫn hoặc luồng byte, chuyển sang hệ màu RGB và resize về 256x256.

    Args:
        source: Đường dẫn file ảnh, bytes, hoặc file-like object từ Streamlit.
        target_size: Kích thước ảnh đầu ra (width, height), mặc định (256, 256).
        filename: Tên file tùy chọn phục vụ kiểm tra định dạng.

    Returns:
        Mảng ảnh RGB kiểu `np.ndarray` có shape `(target_size[1], target_size[0], 3)`
        và dtype `np.uint8`.

    Raises:
        InvalidImageError: Nếu ảnh lỗi hoặc sai định dạng.
        ImageSizeLimitError: Nếu dung lượng ảnh vượt giới hạn 10MB.
    """
    # TODO: Dương Quỳnh Trang (2351160559) cài đặt thuật toán đọc ảnh bằng Pillow/OpenCV,
    # chuyển đổi sang RGB (xử lý ảnh RGBA/Grayscale) và resize về target_size (256x256).
    validate_image_file(source, filename=filename)
    width, height = target_size
    mock_image = np.zeros((height, width, 3), dtype=np.uint8)
    return mock_image


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vector đặc trưng theo chuẩn L2 (unit norm) với kiểu dữ liệu float32.

    Args:
        vector: Vector 1 chiều đầu vào (`np.ndarray`).

    Returns:
        Vector 1 chiều `np.ndarray` kiểu `np.float32` có chuẩn L2 bằng 1.0
        (nếu vector toàn 0 thì trả về vector 0 để tránh lỗi chia cho 0).
    """
    # TODO: Dương Quỳnh Trang (2351160559) hoàn thiện kiểm tra đầu vào và chuẩn hóa L2 chuẩn.
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        return (vec / norm).astype(np.float32)
    return vec
