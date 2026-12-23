"""Module trích xuất đặc trưng màu sắc bằng HSV Color Histogram.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from core.errors import FeatureExtractionError
from core.image_utils import l2_normalize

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
    if (
        image_rgb is None
        or not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
    ):
        raise FeatureExtractionError("Ảnh đầu vào cho HSV Histogram phải có dạng (H, W, 3).")

    img_u8 = image_rgb if image_rgb.dtype == np.uint8 else image_rgb.astype(np.uint8)
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
    return l2_normalize(hist.flatten())


def visualize_hsv_histogram(
    image_rgb: np.ndarray,
    bins: Tuple[int, int, int] = (36, 32, 32),
    figsize: Tuple[float, float] = (5.0, 3.2),
    dpi: int = 120,
) -> np.ndarray:
    """Vẽ biểu đồ phân bố 3 kênh màu HSV (Hue, Saturation, Value) sang ảnh RGB `uint8`.

    Args:
        image_rgb: Mảng ảnh màu 3 kênh đầu vào, shape `(H, W, 3)`, dtype `uint8`.
        bins: Số bin cho 3 kênh `(H, S, V)`, mặc định `(36, 32, 32)`.
        figsize: Kích thước biểu đồ Matplotlib theo inch `(width, height)`.
        dpi: Độ phân giải xuất ảnh (dots per inch).

    Returns:
        Mảng ảnh RGB kiểu `np.ndarray`, dtype `np.uint8`, shape `(H, W, 3)`
        hiển thị trực tiếp qua `st.image()`.

    Raises:
        FeatureExtractionError: Nếu ảnh đầu vào không phải mảng 3 kênh `(H, W, 3)` hợp lệ.
    """
    if (
        image_rgb is None
        or not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] <= 0
        or image_rgb.shape[1] <= 0
    ):
        raise FeatureExtractionError("Ảnh đầu vào cho visualize_hsv_histogram phải có dạng (H, W, 3).")

    if len(bins) != 3 or any(int(b) <= 0 for b in bins):
        raise FeatureExtractionError("Tham số bins phải gồm 3 số nguyên dương cho (H, S, V).")

    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    img_u8 = (
        image_rgb
        if image_rgb.dtype == np.uint8
        else np.clip(image_rgb, 0, 255).astype(np.uint8)
    )
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)

    h_bins, s_bins, v_bins = int(bins[0]), int(bins[1]), int(bins[2])
    hist_h = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).flatten()

    for hist in (hist_h, hist_s, hist_v):
        total = float(np.sum(hist))
        if total > 0.0:
            hist /= total

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    try:
        ax.plot(np.linspace(0.0, 1.0, len(hist_h)), hist_h, color="#e53935", linewidth=1.8, label="Hue (H)")
        ax.plot(np.linspace(0.0, 1.0, len(hist_s)), hist_s, color="#43a047", linewidth=1.8, label="Saturation (S)")
        ax.plot(np.linspace(0.0, 1.0, len(hist_v)), hist_v, color="#1e88e5", linewidth=1.8, label="Value (V)")
        ax.fill_between(np.linspace(0.0, 1.0, len(hist_h)), hist_h, color="#e53935", alpha=0.12)
        ax.set_title("Phân bố kênh màu HSV", fontsize=10)
        ax.set_xlabel("Dải giá trị chuẩn hóa [0..1]", fontsize=8.5)
        ax.set_ylabel("Tỷ lệ điểm ảnh", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()

        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        rgba_buf = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
        rgb_img = np.ascontiguousarray(rgba_buf[:, :, :3])
    finally:
        plt.close(fig)

    return rgb_img
