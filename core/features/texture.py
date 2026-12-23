"""Trích xuất đặc trưng kết cấu bằng Uniform Local Binary Patterns (LBP)."""

from __future__ import annotations

import cv2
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


def visualize_lbp(
    img_bgr: np.ndarray,
    num_points: int = 24,
    radius: int = 3,
) -> np.ndarray:
    """Trả về ảnh bản đồ kết cấu Uniform LBP chuẩn hóa trực quan dạng RGB uint8 (H, W, 3)."""
    img_bgr = _validate_rgb_image(img_bgr, "LBP")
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
        if img_bgr.dtype == np.uint8:
            img_u8 = img_bgr
        else:
            scale = 255.0 if float(np.max(img_bgr)) <= 1.0 else 1.0
            img_u8 = np.clip(img_bgr * scale, 0, 255).astype(np.uint8)
        gray_u8 = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
        lbp_map = local_binary_pattern(
            gray_u8, P=int(num_points), R=int(radius), method="uniform"
        )
        max_val = float(np.max(lbp_map))
        if max_val > 0.0:
            norm_u8 = np.clip((lbp_map / max_val) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm_u8 = np.zeros_like(gray_u8, dtype=np.uint8)
        colored_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_VIRIDIS)
        return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)
    except FeatureExtractionError:
        raise
    except Exception as exc:
        raise FeatureExtractionError("Không thể trực quan hóa đặc trưng LBP.") from exc
