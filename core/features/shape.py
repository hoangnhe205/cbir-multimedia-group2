"""Trích xuất đặc trưng hình dạng bằng Histogram of Oriented Gradients (HOG)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from skimage import exposure
from skimage.color import rgb2gray
from skimage.feature import hog

from core.errors import FeatureExtractionError

SHAPE_DIM: int = 1764


def _validate_hog_inputs(
    image: np.ndarray,
    orientations: int,
    pixels_per_cell: Tuple[int, int],
    cells_per_block: Tuple[int, int],
) -> Tuple[np.ndarray, int, Tuple[int, int], Tuple[int, int]]:
    if (
        image is None
        or not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] < 3
        or image.shape[1] < 3
    ):
        raise FeatureExtractionError(
            "Ảnh đầu vào cho HOG phải có shape (H, W, 3) và kích thước hợp lệ."
        )
    if not np.issubdtype(image.dtype, np.number) or not np.all(np.isfinite(image)):
        raise FeatureExtractionError("Ảnh đầu vào cho HOG chứa dữ liệu không hợp lệ.")
    if (
        isinstance(orientations, bool)
        or not isinstance(orientations, (int, np.integer))
        or orientations <= 0
    ):
        raise FeatureExtractionError("orientations của HOG phải là số nguyên dương.")

    raw_ppc = tuple(pixels_per_cell)
    raw_cpb = tuple(cells_per_block)
    if len(raw_ppc) != 2 or len(raw_cpb) != 2:
        raise FeatureExtractionError("Tham số cell/block phải gồm đúng hai giá trị.")
    ppc = tuple(int(v) for v in raw_ppc)
    cpb = tuple(int(v) for v in raw_cpb)
    if any(float(raw) != converted for raw, converted in zip(raw_ppc + raw_cpb, ppc + cpb)):
        raise FeatureExtractionError("Tham số cell/block phải là số nguyên.")
    if any(v <= 0 for v in ppc + cpb):
        raise FeatureExtractionError("Tham số cell/block phải là số nguyên dương.")
    return image, int(orientations), ppc, cpb


def extract_hog_features(
    image_rgb: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (32, 32),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Trả về vector HOG L2; với ảnh 256x256 và tham số mặc định có 1764 chiều."""
    image_rgb, orient_int, ppc, cpb = _validate_hog_inputs(
        image_rgb, orientations, pixels_per_cell, cells_per_block
    )

    try:
        gray = rgb2gray(image_rgb)
        vec = hog(
            gray,
            orientations=orient_int,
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


def visualize_hog(
    img_bgr: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (16, 16),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Trả về ảnh trực quan hóa biên/gradient HOG dạng RGB uint8 (H, W, 3)."""
    img_bgr, orient_int, ppc, cpb = _validate_hog_inputs(
        img_bgr, orientations, pixels_per_cell, cells_per_block
    )

    try:
        if img_bgr.dtype == np.uint8:
            img_u8 = img_bgr
        else:
            scale = 255.0 if float(np.max(img_bgr)) <= 1.0 else 1.0
            img_u8 = np.clip(img_bgr * scale, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        _, hog_img = hog(
            gray,
            orientations=orient_int,
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            visualize=True,
        )
        hog_max = float(np.max(hog_img))
        if hog_max > 0.0:
            rescaled = exposure.rescale_intensity(
                hog_img, in_range=(0.0, hog_max), out_range=(0, 255)
            )
            gray_u8 = np.clip(rescaled, 0, 255).astype(np.uint8)
        else:
            gray_u8 = np.zeros(gray.shape, dtype=np.uint8)
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB).astype(np.uint8)
    except FeatureExtractionError:
        raise
    except Exception as exc:
        raise FeatureExtractionError("Không thể trực quan hóa đặc trưng HOG.") from exc
