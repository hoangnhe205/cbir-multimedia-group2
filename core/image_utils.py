"""Module tiền xử lý ảnh chuẩn hóa đầu vào cho hệ thống CBIR.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import cv2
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


def is_rembg_available() -> bool:
    """Kiểm tra xem thư viện `rembg` đã được cài đặt chưa (lazy import)."""
    try:
        import rembg  # noqa: F401

        return True
    except Exception:
        return False


def extract_foreground(
    img_bgr: np.ndarray,
    method: str = "grabcut",
    crop_tight: bool = True,
    padding: int = 8,
    bg_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Tách nền và cắt gọn vật thể chính từ ảnh BGR.

    Args:
        img_bgr: Mảng ảnh BGR đầu vào, shape `(H, W, 3)`, dtype `uint8`.
        method: Phương pháp tách nền (`"grabcut"` mặc định hoặc `"rembg"`).
        crop_tight: Nếu `True`, cắt gọn ảnh theo bounding box vật thể + `padding`.
        padding: Số pixel lề thêm vào quanh bounding box khi `crop_tight=True`.
        bg_color: Màu nền thay thế `(B, G, R)`, mặc định `(0, 0, 0)`.

    Returns:
        Ảnh BGR `np.ndarray` (`uint8`, 3 kênh) đã tách nền/cắt vật thể chính.

    Raises:
        ValueError: Nếu ảnh đầu vào không hợp lệ hoặc `method` không thuộc `{"grabcut", "rembg"}`.
        RuntimeError: Nếu chọn `method="rembg"` nhưng chưa cài đặt `rembg`.
    """
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.shape[0] == 0
        or img_bgr.shape[1] == 0
    ):
        raise ValueError("Ảnh đầu vào cho extract_foreground phải là mảng BGR (H, W, 3) khác rỗng.")

    if method not in {"grabcut", "rembg"}:
        raise ValueError(f"Phương pháp '{method}' không hợp lệ. Chỉ hỗ trợ 'grabcut' hoặc 'rembg'.")

    img_u8 = img_bgr if img_bgr.dtype == np.uint8 else img_bgr.astype(np.uint8)
    h, w = img_u8.shape[:2]

    if method == "rembg":
        try:
            import rembg
        except Exception as exc:
            raise RuntimeError(
                "Thư viện 'rembg' chưa được cài đặt. Hãy cài đặt 'rembg' hoặc chuyển sang method='grabcut'."
            ) from exc

        img_rgb = cv2.cvtColor(img_u8, cv2.COLOR_BGR2RGB)
        pil_in = Image.fromarray(img_rgb)
        pil_out = rembg.remove(pil_in)
        rgba = np.asarray(pil_out.convert("RGBA"), dtype=np.uint8)
        fg_mask = rgba[:, :, 3] > 0
    else:
        if h < 4 or w < 4:
            return img_u8.copy()

        margin_x = max(1, int(round(w * 0.1)))
        margin_y = max(1, int(round(h * 0.1)))
        rect_w = max(1, w - 2 * margin_x)
        rect_h = max(1, h - 2 * margin_y)
        rect = (margin_x, margin_y, rect_w, rect_h)

        mask = np.zeros((h, w), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)

        try:
            cv2.grabCut(img_u8, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            fg_mask = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        except cv2.error:
            return img_u8.copy()

    if not np.any(fg_mask) or int(np.sum(fg_mask)) < max(1, int(0.01 * h * w)):
        return img_u8.copy()

    result = np.empty_like(img_u8)
    result[:, :] = np.asarray(bg_color, dtype=np.uint8)
    result[fg_mask] = img_u8[fg_mask]

    if crop_tight:
        ys, xs = np.where(fg_mask)
        pad = max(0, int(padding))
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(h, int(ys.max()) + 1 + pad)
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(w, int(xs.max()) + 1 + pad)
        result = result[y1:y2, x1:x2]

    return result
