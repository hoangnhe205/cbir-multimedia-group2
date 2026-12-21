"""Module trích xuất đặc trưng kết cấu bằng Local Binary Patterns (LBP).

Phụ trách: Triệu Thị Tuyết Mai (2351160535) - nhánh `feature/texture-shape-fusion`.
"""

from __future__ import annotations

import numpy as np

from core.errors import FeatureExtractionError

TEXTURE_DIM: int = 26


def extract_lbp_features(
    image_rgb: np.ndarray,
    num_points: int = 24,
    radius: int = 3,
) -> np.ndarray:
    """Trích xuất vector đặc trưng kết cấu (Texture) sử dụng Uniform LBP.

    Args:
        image_rgb: Mảng ảnh RGB đầu vào, shape `(256, 256, 3)`, dtype `uint8`.
        num_points: Số điểm lân cận lấy mẫu trên đường tròn (P), mặc định 24.
        radius: Bán kính đường tròn lân cận (R), mặc định 3.

    Returns:
        Vector histogram kết cấu 1D kiểu `np.ndarray` (`np.float32`),
        shape `(num_points + 2,)` (mặc định 26 chiều), đã chuẩn hóa L2.

    Raises:
        FeatureExtractionError: Nếu ảnh đầu vào không hợp lệ.
    """
    # TODO: Triệu Thị Tuyết Mai (2351160535) cài đặt thuật toán chuyển ảnh sang grayscale,
    # tính skimage.feature.local_binary_pattern(..., method="uniform"), lập histogram và chuẩn hóa L2.
    if image_rgb is None or getattr(image_rgb, "ndim", 0) != 3:
        raise FeatureExtractionError("Ảnh đầu vào cho LBP phải có 3 chiều (H, W, 3).")

    dim = int(num_points + 2)
    mock_vec = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.float32)
    return mock_vec
