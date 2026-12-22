"""Ghép nối đa đặc trưng có trọng số (HSV, LBP và HOG)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.errors import FeatureExtractionError, InvalidWeightError
from core.features.color import COLOR_DIM, extract_hsv_histogram
from core.features.shape import SHAPE_DIM, extract_hog_features
from core.features.texture import TEXTURE_DIM, extract_lbp_features

FUSED_DIM: int = COLOR_DIM + TEXTURE_DIM + SHAPE_DIM
DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.4, 0.3, 0.3)


def validate_weights(weights: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Kiểm tra và chuẩn hóa ba trọng số HSV, LBP, HOG."""
    try:
        values = tuple(weights)
    except (TypeError, ValueError) as exc:
        raise InvalidWeightError("Trọng số phải là một dãy gồm đúng 3 giá trị số.") from exc
    if len(values) != 3:
        raise InvalidWeightError("Cần truyền đúng 3 trọng số (HSV, LBP, HOG).")
    try:
        numeric = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidWeightError("Các trọng số phải là số hữu hạn không âm.") from exc
    if not all(np.isfinite(value) for value in numeric):
        raise InvalidWeightError("Trọng số không được là NaN hoặc Inf.")
    if any(value < 0.0 for value in numeric):
        raise InvalidWeightError("Trọng số đặc trưng không được nhận giá trị âm.")
    total = float(sum(numeric))
    if not np.isfinite(total) or total <= 0.0:
        raise InvalidWeightError("Tổng 3 trọng số phải lớn hơn 0 và hữu hạn.")
    return tuple(value / total for value in numeric)


def _validated_unit_vector(vector: np.ndarray, expected_dim: int, name: str) -> np.ndarray:
    if (
        vector is None
        or not isinstance(vector, np.ndarray)
        or vector.ndim != 1
        or vector.shape[0] != expected_dim
        or not np.issubdtype(vector.dtype, np.number)
        or not np.all(np.isfinite(vector))
    ):
        raise FeatureExtractionError(
            f"Vector {name} phải là vector 1D hữu hạn có đúng {expected_dim} chiều."
        )
    vec = vector.astype(np.float32, copy=False)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        raise FeatureExtractionError(f"Vector {name} không được là vector 0.")
    return vec / norm


def fuse_features(
    color_vec: np.ndarray,
    texture_vec: np.ndarray,
    shape_vec: np.ndarray,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Nhân từng nhánh đã L2-normalize với sqrt(trọng số), nối và L2-normalize."""
    w_color, w_texture, w_shape = validate_weights(weights)
    color = _validated_unit_vector(color_vec, COLOR_DIM, "HSV")
    texture = _validated_unit_vector(texture_vec, TEXTURE_DIM, "LBP")
    shape = _validated_unit_vector(shape_vec, SHAPE_DIM, "HOG")

    fused = np.concatenate(
        (
            color * np.sqrt(w_color),
            texture * np.sqrt(w_texture),
            shape * np.sqrt(w_shape),
        )
    ).astype(np.float32, copy=False)
    norm = float(np.linalg.norm(fused))
    if not np.isfinite(norm) or norm <= 0.0:
        raise FeatureExtractionError("Không thể chuẩn hóa vector đặc trưng tổng hợp.")
    return (fused / norm).astype(np.float32)


def extract_all_features(
    image_rgb: np.ndarray,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Trích xuất HSV, LBP, HOG và ghép thành vector mặc định 2302 chiều."""
    validate_weights(weights)
    try:
        color_vec = extract_hsv_histogram(image_rgb)
        texture_vec = extract_lbp_features(image_rgb)
        shape_vec = extract_hog_features(image_rgb)
        return fuse_features(color_vec, texture_vec, shape_vec, weights=weights)
    except (FeatureExtractionError, InvalidWeightError):
        raise
    except Exception as exc:
        raise FeatureExtractionError("Pipeline trích xuất đặc trưng thất bại.") from exc
