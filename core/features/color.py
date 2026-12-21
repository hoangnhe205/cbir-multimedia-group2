"""Module trích xuất đặc trưng màu sắc bằng HSV Color Histogram.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.errors import FeatureExtractionError

COLOR_DIM: int = 512


def extract_hsv_histogram(
    image_rgb: np.ndarray,
    bins: Tuple[int, int, int] = (8, 8, 8),
) -> np.ndarray:
    """Trích xuất vector đặc trưng màu sắc HSV Histogram 3D từ ảnh RGB 256x256.

    Args:
        image_rgb: Mảng ảnh RGB đầu vào, shape `(256, 256, 3)`, dtype `uint8`.
        bins: Số lượng bin cho 3 kênh (H, S, V), mặc định `(8, 8, 8)` -> 512 chiều.

    Returns:
        Vector đặc trưng màu sắc 1D kiểu `np.ndarray` (`np.float32`),
        shape `(bins[0] * bins[1] * bins[2],)` (mặc định 512), đã chuẩn hóa L2.

    Raises:
        FeatureExtractionError: Nếu ảnh đầu vào không đúng định dạng RGB 3 kênh.
    """
    # TODO: Dương Quỳnh Trang (2351160559) cài đặt thuật toán chuyển RGB -> HSV (OpenCV),
    # tính cv2.calcHist cho 3 kênh (H, S, V), trải phẳng (flatten) và chuẩn hóa L2.
    if image_rgb is None or getattr(image_rgb, "ndim", 0) != 3:
        raise FeatureExtractionError("Ảnh đầu vào cho HSV Histogram phải có 3 chiều (H, W, 3).")

    dim = int(bins[0] * bins[1] * bins[2])
    mock_vec = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.float32)
    return mock_vec
