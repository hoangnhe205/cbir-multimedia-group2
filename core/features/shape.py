"""Module trích xuất đặc trưng hình dạng bằng Histogram of Oriented Gradients (HOG).

Phụ trách: Triệu Thị Tuyết Mai (2351160535) - nhánh `feature/texture-shape-fusion`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.errors import FeatureExtractionError

SHAPE_DIM: int = 1764


def extract_hog_features(
    image_rgb: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (32, 32),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Trích xuất vector đặc trưng hình dạng (Shape) sử dụng HOG.

    Với ảnh chuẩn 256x256, `pixels_per_cell=(32, 32)`, `cells_per_block=(2, 2)`,
    `orientations=9` => số chiều chuẩn là 7 * 7 * 2 * 2 * 9 = 1764.

    Args:
        image_rgb: Mảng ảnh RGB đầu vào, shape `(256, 256, 3)`, dtype `uint8`.
        orientations: Số hướng gradient, mặc định 9.
        pixels_per_cell: Kích thước mỗi ô (pixels), mặc định `(32, 32)`.
        cells_per_block: Số ô trong mỗi khối chuẩn hóa, mặc định `(2, 2)`.

    Returns:
        Vector đặc trưng hình dạng 1D kiểu `np.ndarray` (`np.float32`),
        shape `(1764,)` với tham số mặc định, đã chuẩn hóa L2.

    Raises:
        FeatureExtractionError: Nếu ảnh đầu vào không hợp lệ.
    """
    # TODO: Triệu Thị Tuyết Mai (2351160535) cài đặt thuật toán chuyển grayscale,
    # gọi skimage.feature.hog(..., block_norm="L2-Hys", feature_vector=True) và chuẩn hóa L2.
    if image_rgb is None or getattr(image_rgb, "ndim", 0) != 3:
        raise FeatureExtractionError("Ảnh đầu vào cho HOG phải có 3 chiều (H, W, 3).")

    mock_vec = np.full(SHAPE_DIM, 1.0 / np.sqrt(SHAPE_DIM), dtype=np.float32)
    return mock_vec
