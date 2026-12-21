"""Module ghép nối đa đặc trưng có trọng số (Weighted Multi-Feature Fusion).

Phụ trách: Triệu Thị Tuyết Mai (2351160535) - nhánh `feature/texture-shape-fusion`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.errors import FeatureExtractionError, InvalidWeightError
from core.features.color import COLOR_DIM, extract_hsv_histogram
from core.features.shape import SHAPE_DIM, extract_hog_features
from core.features.texture import TEXTURE_DIM, extract_lbp_features

FUSED_DIM: int = COLOR_DIM + TEXTURE_DIM + SHAPE_DIM  # 512 + 26 + 1764 = 2302
DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.4, 0.3, 0.3)


def validate_weights(
    weights: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Kiểm tra và chuẩn hóa bộ trọng số (w_color, w_texture, w_shape) theo quy tắc BR03.

    Args:
        weights: Bộ 3 trọng số không âm `(w_color, w_texture, w_shape)`.

    Returns:
        Bộ 3 trọng số đã chuẩn hóa sao cho tổng bằng 1.0.

    Raises:
        InvalidWeightError: Nếu không đủ 3 phần tử, có trọng số < 0, hoặc tổng <= 0.
    """
    # TODO: Triệu Thị Tuyết Mai (2351160535) kiểm tra kỹ các trường hợp biên (NaN, Inf, âm).
    if len(weights) != 3:
        raise InvalidWeightError("Cần truyền đúng 3 trọng số (HSV, LBP, HOG).")

    w_c, w_t, w_s = (float(weights[0]), float(weights[1]), float(weights[2]))
    if w_c < 0.0 or w_t < 0.0 or w_s < 0.0:
        raise InvalidWeightError("Trọng số đặc trưng không được nhận giá trị âm.")

    total = w_c + w_t + w_s
    if total <= 0.0:
        raise InvalidWeightError("Tổng 3 trọng số (HSV + LBP + HOG) phải lớn hơn 0.")

    return (w_c / total, w_t / total, w_s / total)


def fuse_features(
    color_vec: np.ndarray,
    texture_vec: np.ndarray,
    shape_vec: np.ndarray,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Ghép nối 3 vector đặc trưng (HSV, LBP, HOG) theo trọng số và chuẩn hóa L2.

    Args:
        color_vec: Vector màu sắc HSV (1D `float32`, chuẩn hóa L2, 512 chiều).
        texture_vec: Vector kết cấu LBP (1D `float32`, chuẩn hóa L2, 26 chiều).
        shape_vec: Vector hình dạng HOG (1D `float32`, chuẩn hóa L2, 1764 chiều).
        weights: Trọng số `(w_color, w_texture, w_shape)`, mặc định `(0.4, 0.3, 0.3)`.

    Returns:
        Vector đa đặc trưng 1D kiểu `np.ndarray` (`np.float32`), shape `(2302,)`,
        đã chuẩn hóa L2.

    Raises:
        InvalidWeightError: Nếu trọng số không hợp lệ.
        FeatureExtractionError: Nếu một trong các vector đầu vào rỗng hoặc sai chiều.
    """
    # TODO: Triệu Thị Tuyết Mai (2351160535) cài đặt công thức ghép nối đa đặc trưng có trọng số
    # (VD: nhân trọng số sqrt(w_i) hoặc w_i vào từng nhánh đã L2-normalize rồi concatenate và L2-normalize lại).
    validate_weights(weights)
    if color_vec is None or texture_vec is None or shape_vec is None:
        raise FeatureExtractionError("Thiếu vector đặc trưng đầu vào khi ghép nối.")

    dim = int(len(color_vec) + len(texture_vec) + len(shape_vec))
    mock_fused = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.float32)
    return mock_fused


def extract_all_features(
    image_rgb: np.ndarray,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Pipeline tiện ích: trích xuất đồng thời HSV, LBP, HOG và ghép thành vector 2302 chiều.

    Args:
        image_rgb: Mảng ảnh RGB 256x256 (`uint8`).
        weights: Bộ trọng số `(w_color, w_texture, w_shape)`.

    Returns:
        Vector đa đặc trưng 1D `float32` đã chuẩn hóa L2, shape `(2302,)`.
    """
    # TODO: Triệu Thị Tuyết Mai (2351160535) tối ưu pipeline trích xuất và xử lý ngoại lệ chi tiết.
    color_vec = extract_hsv_histogram(image_rgb)
    texture_vec = extract_lbp_features(image_rgb)
    shape_vec = extract_hog_features(image_rgb)
    return fuse_features(color_vec, texture_vec, shape_vec, weights=weights)
