"""Trích xuất đặc trưng kết cấu bằng Uniform Local Binary Patterns (LBP)."""

from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern

from core.errors import FeatureExtractionError

TEXTURE_DIM: int = 26


def _validate_rgb_image(image_rgb: np.ndarray, feature_name: str) -> np.ndarray:
    if (
        image_rgb is None
        or not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] < 3
        or image_rgb.shape[1] < 3
    ):
        raise FeatureExtractionError(
            f"Ảnh đầu vào cho {feature_name} phải có shape (H, W, 3) và kích thước hợp lệ."
        )
    if not np.issubdtype(image_rgb.dtype, np.number) or not np.all(np.isfinite(image_rgb)):
        raise FeatureExtractionError(f"Ảnh đầu vào cho {feature_name} chứa dữ liệu không hợp lệ.")
    return image_rgb


def extract_lbp_features(
    image_rgb: np.ndarray,
    num_points: int = 24,
    radius: int = 3,
) -> np.ndarray:
    """Trả về histogram Uniform LBP đã chuẩn hóa L2; mặc định có 26 chiều."""
    image_rgb = _validate_rgb_image(image_rgb, "LBP")
    if (
        isinstance(num_points, bool)
        or not isinstance(num_points, (int, np.integer))
        or num_points <= 0
        or isinstance(radius, bool)
        or not isinstance(radius, (int, np.integer))
        or radius <= 0
    ):
        raise FeatureExtractionError("num_points và radius của LBP phải là số nguyên dương.")

    try:
        gray = rgb2gray(image_rgb)
        # LBP được tính trên ảnh xám; đưa về thang 8-bit để tránh cảnh báo
        # về độ chính xác khi xử lý ảnh float có dải giá trị [0, 1].
        gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        lbp = local_binary_pattern(gray_u8, P=int(num_points), R=int(radius), method="uniform")
        bins = np.arange(0, int(num_points) + 3, dtype=np.float64)
        hist, _ = np.histogram(lbp.ravel(), bins=bins)
        vec = hist.astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Histogram LBP rỗng hoặc không hợp lệ.")
        return (vec / norm).astype(np.float32)
    except FeatureExtractionError:
        raise
    except Exception as exc:
        raise FeatureExtractionError("Không thể trích xuất đặc trưng LBP.") from exc
