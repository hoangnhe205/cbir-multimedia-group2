"""Module tiền xử lý ảnh chuẩn hóa đầu vào cho hệ thống CBIR.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.errors import ImageSizeLimitError, InvalidImageError

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
SUPPORTED_PIL_FORMATS: Tuple[str, ...] = ("JPEG", "PNG")
IMAGE_SIZE: Tuple[int, int] = (256, 256)
MAX_FILE_SIZE_MB: int = 10
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024


def _read_source_bytes(
    source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
) -> Tuple[bytes, Optional[str]]:
    """Đọc dữ liệu bytes từ đường dẫn, bytes hoặc file-like object."""
    if source is None:
        raise InvalidImageError("Nguồn ảnh đầu vào bị rỗng.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidImageError(f"Không tìm thấy file ảnh: {path}")
        return path.read_bytes(), filename or path.name

    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source), filename

    if hasattr(source, "read"):
        inferred_name = filename or getattr(source, "name", None)
        pos = source.tell() if hasattr(source, "tell") else None
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            data = source.read()
        finally:
            if pos is not None and hasattr(source, "seek"):
                source.seek(pos)
        if not isinstance(data, (bytes, bytearray)):
            raise InvalidImageError("Luồng dữ liệu ảnh không trả về bytes hợp lệ.")
        return bytes(data), inferred_name

    raise InvalidImageError("Kiểu nguồn ảnh đầu vào không được hỗ trợ.")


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
    data, resolved_name = _read_source_bytes(source, filename=filename)

    if resolved_name is not None:
        ext = Path(resolved_name).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise InvalidImageError(
                f"Định dạng '{ext}' không được hỗ trợ. Chỉ chấp nhận JPG/JPEG và PNG."
            )

    if len(data) == 0:
        raise InvalidImageError("File ảnh bị rỗng.")

    if len(data) > MAX_FILE_SIZE_BYTES:
        raise ImageSizeLimitError(
            f"Dung lượng ảnh ({len(data) / (1024 * 1024):.2f}MB) vượt quá giới hạn {MAX_FILE_SIZE_MB}MB."
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img_format = img.format
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File ảnh bị hỏng hoặc không đúng định dạng ảnh hợp lệ.") from exc

    if img_format not in SUPPORTED_PIL_FORMATS:
        raise InvalidImageError(
            f"Định dạng ảnh '{img_format}' không được hỗ trợ. Chỉ chấp nhận JPG/JPEG và PNG."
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
    validate_image_file(source, filename=filename)
    data, _ = _read_source_bytes(source, filename=filename)

    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb_img = img.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
            return np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Không thể đọc và tiền xử lý ảnh đầu vào.") from exc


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
