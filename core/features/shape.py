"""Trích xuất đặc trưng hình dạng bằng Histogram of Oriented Gradients (HOG)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog

from core.errors import FeatureExtractionError

SHAPE_DIM: int = 1764


def extract_hog_features(
    image_rgb: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (32, 32),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Trả về vector HOG L2; với ảnh 256x256 và tham số mặc định có 1764 chiều."""
    if (
        image_rgb is None
        or not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] < 3
        or image_rgb.shape[1] < 3
    ):
        raise FeatureExtractionError(
            "Ảnh đầu vào cho HOG phải có shape (H, W, 3) và kích thước hợp lệ."
        )
    if not np.issubdtype(image_rgb.dtype, np.number) or not np.all(np.isfinite(image_rgb)):
        raise FeatureExtractionError("Ảnh đầu vào cho HOG chứa dữ liệu không hợp lệ.")
    if (
        isinstance(orientations, bool)
        or not isinstance(orientations, (int, np.integer))
        or orientations <= 0
    ):
        raise FeatureExtractionError("orientations của HOG phải là số nguyên dương.")

    try:
        raw_ppc = tuple(pixels_per_cell)
        raw_cpb = tuple(cells_per_block)
        if len(raw_ppc) != 2 or len(raw_cpb) != 2:
            raise ValueError("Tham số cell/block phải gồm đúng hai giá trị.")
        ppc = tuple(int(v) for v in raw_ppc)
        cpb = tuple(int(v) for v in raw_cpb)
        if any(float(raw) != converted for raw, converted in zip(raw_ppc + raw_cpb, ppc + cpb)):
            raise ValueError("Tham số cell/block phải là số nguyên.")
        if any(v <= 0 for v in ppc + cpb):
            raise ValueError("Tham số cell/block phải là số nguyên dương.")
        gray = rgb2gray(image_rgb)
        vec = hog(
            gray,
            orientations=int(orientations),
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            feature_vector=True,
        )
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.size == 0 or not np.all(np.isfinite(vec)) or not np.isfinite(norm):
            raise ValueError("Vector HOG rỗng hoặc không hữu hạn.")
        if norm > 0:
            vec = vec / norm
        return vec.astype(np.float32)
    except FeatureExtractionError:
        raise
    except Exception as exc:
        raise FeatureExtractionError("Không thể trích xuất đặc trưng HOG.") from exc
