"""Trực quan hóa bản đồ nhiệt giải thích độ tương đồng không gian (Explainable Heatmap).

Chạy thuần trên CPU chỉ với OpenCV và NumPy, không phụ thuộc PyTorch hay GPU.
"""

from __future__ import annotations

import cv2
import numpy as np


def _validate_bgr_image(img_bgr: np.ndarray, name: str) -> np.ndarray:
    """Kiểm tra ảnh đầu vào dạng np.ndarray (H, W, 3) hợp lệ."""
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.shape[0] < 2
        or img_bgr.shape[1] < 2
    ):
        raise ValueError(f"Ảnh {name} phải là np.ndarray có shape (H, W, 3) hợp lệ.")
    if not np.issubdtype(img_bgr.dtype, np.number) or not np.all(np.isfinite(img_bgr)):
        raise ValueError(f"Ảnh {name} chứa giá trị không hợp lệ.")
    return img_bgr


def _to_uint8_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Chuẩn hóa ảnh BGR về kiểu uint8 [0, 255]."""
    if img_bgr.dtype == np.uint8:
        return img_bgr
    scale = 255.0 if float(np.max(img_bgr)) <= 1.0 else 1.0
    return np.clip(img_bgr * scale, 0, 255).astype(np.uint8)


def _extract_patch_descriptor(patch_bgr: np.ndarray) -> np.ndarray:
    """Trích xuất vector đặc trưng cục bộ gọn nhẹ (HSV + gradient orientation) chuẩn hóa L2."""
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten()

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang_bins = np.mod((ang / 45.0).astype(np.int32), 8)
    grad_hist = np.bincount(ang_bins.ravel(), weights=mag.ravel(), minlength=8).astype(np.float32)

    vec = np.concatenate([hist_h, hist_s, hist_v, grad_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _extract_grid_descriptors(img_u8: np.ndarray, grid_size: int) -> np.ndarray:
    """Chia ảnh thành lưới grid_size x grid_size ô và trích xuất descriptor cho từng ô."""
    work_side = max(128, grid_size * 16)
    resized = cv2.resize(img_u8, (work_side, work_side), interpolation=cv2.INTER_AREA)
    step = work_side // grid_size

    descriptors = []
    for r in range(grid_size):
        y0, y1 = r * step, (r + 1) * step
        for c in range(grid_size):
            x0, x1 = c * step, (c + 1) * step
            descriptors.append(_extract_patch_descriptor(resized[y0:y1, x0:x1]))
    return np.vstack(descriptors).astype(np.float32)


def generate_similarity_heatmap(
    query_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    grid_size: int = 8,
) -> np.ndarray:
    """Tạo bản đồ nhiệt 2D float32 [0.0, 1.0] thể hiện vùng khớp trên candidate_bgr."""
    query_bgr = _validate_bgr_image(query_bgr, "truy vấn")
    candidate_bgr = _validate_bgr_image(candidate_bgr, "ứng viên")
    if isinstance(grid_size, bool) or not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("grid_size phải là số nguyên >= 2.")

    g_size = int(grid_size)
    cand_h, cand_w = candidate_bgr.shape[:2]

    q_u8 = _to_uint8_bgr(query_bgr)
    c_u8 = _to_uint8_bgr(candidate_bgr)

    q_desc = _extract_grid_descriptors(q_u8, g_size)
    c_desc = _extract_grid_descriptors(c_u8, g_size)

    # Độ tương đồng cosine giữa từng patch của ảnh ứng viên và tất cả patch của ảnh truy vấn
    sim_matrix = c_desc @ q_desc.T
    max_sim = np.max(sim_matrix, axis=1)
    top_k = min(3, sim_matrix.shape[1])
    top_mean = np.mean(np.sort(sim_matrix, axis=1)[:, -top_k:], axis=1)
    patch_scores = (0.75 * max_sim + 0.25 * top_mean).reshape(g_size, g_size).astype(np.float32)

    upscaled = cv2.resize(patch_scores, (cand_w, cand_h), interpolation=cv2.INTER_CUBIC)
    sigma = max(1.0, min(cand_h, cand_w) / (g_size * 2.0))
    smoothed = cv2.GaussianBlur(upscaled, (0, 0), sigmaX=sigma, sigmaY=sigma)

    h_min = float(np.min(smoothed))
    h_max = float(np.max(smoothed))
    if h_max > h_min + 1e-8:
        norm_map = (smoothed - h_min) / (h_max - h_min)
    else:
        norm_map = np.clip(smoothed, 0.0, 1.0)
    return np.clip(norm_map, 0.0, 1.0).astype(np.float32)


def overlay_heatmap(
    img_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Phủ heatmap lên img_bgr với bảng màu JET và trả về ảnh RGB uint8 (H, W, 3)."""
    img_bgr = _validate_bgr_image(img_bgr, "nền")
    if (
        heatmap is None
        or not isinstance(heatmap, np.ndarray)
        or heatmap.ndim != 2
        or heatmap.shape != img_bgr.shape[:2]
    ):
        raise ValueError("heatmap phải là mảng 2D có kích thước khớp (H, W) của img_bgr.")
    if not np.issubdtype(heatmap.dtype, np.number) or not np.all(np.isfinite(heatmap)):
        raise ValueError("heatmap chứa giá trị không hợp lệ.")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.integer, np.floating))
        or not np.isfinite(float(alpha))
        or not (0.0 <= float(alpha) <= 1.0)
    ):
        raise ValueError("alpha phải nằm trong đoạn [0.0, 1.0].")

    img_u8 = _to_uint8_bgr(img_bgr)
    heat_f = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    heat_u8 = np.clip(heat_f * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    alpha_f = float(alpha)
    blended_bgr = cv2.addWeighted(img_u8, 1.0 - alpha_f, colored_bgr, alpha_f, 0.0)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)


def explain_match_visual(
    query_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    grid_size: int = 8,
    alpha: float = 0.45,
) -> np.ndarray:
    """Tạo trực tiếp ảnh phủ heatmap giải thích cặp ảnh truy vấn - ứng viên (RGB uint8)."""
    heatmap = generate_similarity_heatmap(query_bgr, candidate_bgr, grid_size=grid_size)
    return overlay_heatmap(candidate_bgr, heatmap, alpha=alpha)
