"""Tầng Giao diện (UI) Streamlit cho hệ thống CBIR đa đặc trưng kết hợp Relevance Feedback.

Đồ án môn Đa phương tiện - Nhóm 2 (65HTTT).
Phụ trách: Nguyễn Việt Hoàng (2351160522 - Trưởng nhóm) - nhánh `feat/v2-ui-explainable`.

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import inspect
import io
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from skimage import exposure
from skimage.feature import hog, local_binary_pattern

from core.errors import CBIRError, InvalidFeedbackError, InvalidImageError
from core.features import color as color_module
from core.features import shape as shape_module
from core.features import texture as texture_module
from core.features.fusion import DEFAULT_WEIGHTS, FUSED_DIM, extract_all_features, validate_weights
from core.feedback import rocchio as rocchio_module
from core.feedback.rocchio import rocchio_update
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
from core.indexing import indexer as indexer_module
from core.indexing.indexer import FaissIndexer
from evaluation.metrics import (
    average_precision,
    evaluate_feedback_rounds,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "data" / "sample_images"
FULL_DATASET_DIR = PROJECT_ROOT / "data" / "full_dataset"
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
INDEX_DIR = PROJECT_ROOT / "data" / "index"
INDEX_FILE = INDEX_DIR / "cbir.faiss"
METADATA_FILE = INDEX_DIR / "metadata.pkl"
LATE_FUSION_INDEX_FILES: Dict[str, Path] = {
    "hsv": INDEX_DIR / "cbir_hsv.faiss",
    "lbp": INDEX_DIR / "cbir_lbp.faiss",
    "hog": INDEX_DIR / "cbir_hog.faiss",
}
CLIP_INDEX_FILE = INDEX_DIR / "cbir_clip.faiss"

SEARCH_MODE_EARLY_FUSION = "Thủ công (Early Fusion - v1.0)"
SEARCH_MODE_LATE_FUSION = "Dynamic Late Fusion (v2.0)"
SEARCH_MODE_CLIP = "CLIP Text-to-Image (v2.0)"
SEARCH_MODES: Tuple[str, ...] = (
    SEARCH_MODE_EARLY_FUSION,
    SEARCH_MODE_LATE_FUSION,
    SEARCH_MODE_CLIP,
)

CLASS_FILTER_ALL = "Tất cả"
FEEDBACK_ALGO_ROCCHIO = "Rocchio (v1.0)"
FEEDBACK_ALGO_SVM = "Linear SVM Active Learning (v2.0)"
FEEDBACK_ALGOS: Tuple[str, ...] = (
    FEEDBACK_ALGO_ROCCHIO,
    FEEDBACK_ALGO_SVM,
)

BENCHMARK_CHART_SPECS: Tuple[Tuple[str, str], ...] = (
    ("benchmark_comparison.png", "So sánh hiệu năng các phương pháp (P@10 / mAP)"),
    ("pr_curve.png", "Đường cong Precision-Recall (PR-Curve)"),
    ("confusion_matrix_topk.png", "Ma trận nhầm lẫn Top-K (Confusion Matrix)"),
    ("tsne_corel1k.png", "Trực quan hóa không gian đặc trưng Corel-1K (t-SNE)"),
)

NFR01_SEARCH_LIMIT_MS: float = 1000.0  # NFR01: Tìm kiếm online < 1.0s
NFR01_ROCCHIO_LIMIT_MS: float = 500.0  # NFR01: Cập nhật Rocchio < 0.5s


def _format_duration(elapsed_ms: float) -> str:
    """Định dạng thời gian xử lý gọn gàng sang mili-giây (ms) hoặc giây (s)."""
    if elapsed_ms < 1000.0:
        return f"{elapsed_ms:.2f} ms"
    return f"{elapsed_ms / 1000.0:.3f} s"


def _figure_to_png_bytes(fig: plt.Figure, dpi: int = 150) -> bytes:
    """Chuyển đổi đối tượng `matplotlib.figure.Figure` sang dữ liệu ảnh PNG dạng bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _round_history_to_csv_bytes(table_rows: List[Dict[str, Any]]) -> bytes:
    """Xuất bảng lịch sử tiến triển các vòng sang bytes CSV (UTF-8 with BOM cho Excel)."""
    if not table_rows:
        return b""
    buf = io.StringIO()
    fieldnames = list(table_rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(table_rows)
    return buf.getvalue().encode("utf-8-sig")


def build_rank_map(results: List[Dict[str, Any]]) -> Dict[str, int]:
    """Tạo ánh xạ `str(image_id) -> thứ hạng 1-based` cho danh sách kết quả hiện tại."""
    rank_map: Dict[str, int] = {}
    for rank, item in enumerate(results, start=1):
        key = str(item.get("image_id", item.get("image_path", rank)))
        rank_map[key] = rank
    return rank_map


def compute_rank_delta(
    image_id: Any,
    current_rank: int,
    prev_rank_map: Dict[str, int],
) -> Dict[str, Any]:
    """Tính chênh lệch thứ hạng (1-based) so với vòng ngay trước đó.

    Quy ước:
        - Tăng hạng (prev_rank > current_rank): `▲ +X` (màu xanh lá)
        - Giảm hạng (prev_rank < current_rank): `▼ -X` (màu đỏ)
        - Giữ nguyên (prev_rank == current_rank): `= 0` (màu xám)
        - Mới lọt vào Top-K (không có trong `prev_rank_map`): `Mới` (màu xanh dương)
    """
    key = str(image_id)
    if key not in prev_rank_map:
        return {
            "status": "new",
            "delta": None,
            "label": "Mới",
            "color": "#1565C0",
            "bg": "#E3F2FD",
        }

    prev_rank = int(prev_rank_map[key])
    delta = prev_rank - int(current_rank)
    if delta > 0:
        return {
            "status": "up",
            "delta": delta,
            "label": f"▲ +{delta}",
            "color": "#1B5E20",
            "bg": "#E8F5E9",
        }
    if delta < 0:
        return {
            "status": "down",
            "delta": delta,
            "label": f"▼ {delta}",
            "color": "#B71C1C",
            "bg": "#FFEBEE",
        }
    return {
        "status": "same",
        "delta": 0,
        "label": "= 0",
        "color": "#424242",
        "bg": "#EEEEEE",
    }


def format_rank_delta_badge_html(badge: Dict[str, Any]) -> str:
    """Tạo thẻ HTML huy hiệu nhỏ gọn hiển thị biến động thứ hạng Rocchio."""
    return (
        f'<span style="display:inline-block;padding:1px 7px;border-radius:10px;'
        f'font-size:0.82em;font-weight:600;color:{badge["color"]};'
        f'background-color:{badge["bg"]};margin-left:4px;">{badge["label"]}</span>'
    )


def _normalize_visual_output(vis_obj: Any) -> Any:
    """Chuẩn hóa đối tượng trực quan hóa từ module v2.0 về định dạng `st.image` hiển thị được."""
    if isinstance(vis_obj, plt.Figure):
        png_bytes = _figure_to_png_bytes(vis_obj, dpi=120)
        plt.close(vis_obj)
        return png_bytes
    if isinstance(vis_obj, (bytes, bytearray)):
        return bytes(vis_obj)
    if isinstance(vis_obj, Image.Image):
        return vis_obj
    if isinstance(vis_obj, np.ndarray):
        arr = vis_obj
        if arr.dtype != np.uint8:
            arr_f = np.asarray(arr, dtype=np.float32)
            a_min = float(np.nanmin(arr_f)) if arr_f.size else 0.0
            a_max = float(np.nanmax(arr_f)) if arr_f.size else 0.0
            if a_max <= 1.0 and a_min >= 0.0:
                arr = np.clip(arr_f * 255.0, 0, 255).astype(np.uint8)
            elif a_max > a_min:
                arr = np.clip((arr_f - a_min) / (a_max - a_min) * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.zeros_like(arr_f, dtype=np.uint8)
        return arr
    raise TypeError(f"Định dạng ảnh trực quan không được hỗ trợ: {type(vis_obj).__name__}")


def _fallback_visualize_hsv(image_rgb: np.ndarray) -> bytes:
    """Fallback nội bộ: vẽ biểu đồ phân bố 3 kênh màu H, S, V của ảnh truy vấn."""
    img_u8 = image_rgb if image_rgb.dtype == np.uint8 else np.clip(image_rgb, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

    for hist in (hist_h, hist_s, hist_v):
        total = float(np.sum(hist))
        if total > 0:
            hist /= total

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(np.linspace(0, 1, len(hist_h)), hist_h, color="#e53935", linewidth=1.8, label="Hue (H)")
    ax.plot(np.linspace(0, 1, len(hist_s)), hist_s, color="#43a047", linewidth=1.8, label="Sat (S)")
    ax.plot(np.linspace(0, 1, len(hist_v)), hist_v, color="#1e88e5", linewidth=1.8, label="Val (V)")
    ax.fill_between(np.linspace(0, 1, len(hist_h)), hist_h, color="#e53935", alpha=0.12)
    ax.set_title("Phân bố kênh màu HSV", fontsize=10)
    ax.set_xlabel("Dải giá trị chuẩn hóa [0..1]", fontsize=8.5)
    ax.set_ylabel("Tỷ lệ điểm ảnh", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    png_bytes = _figure_to_png_bytes(fig, dpi=120)
    plt.close(fig)
    return png_bytes


def _fallback_visualize_lbp(image_rgb: np.ndarray) -> np.ndarray:
    """Fallback nội bộ: tạo bản đồ kết cấu Uniform LBP (P=24, R=3) với bảng màu Viridis."""
    img_u8 = image_rgb if image_rgb.dtype == np.uint8 else np.clip(image_rgb, 0, 255).astype(np.uint8)
    gray_u8 = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    lbp_map = local_binary_pattern(gray_u8, P=24, R=3, method="uniform")
    max_val = float(np.max(lbp_map))
    if max_val > 0.0:
        norm_u8 = np.clip((lbp_map / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_u8 = np.zeros_like(gray_u8, dtype=np.uint8)
    colored_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def _fallback_visualize_hog(image_rgb: np.ndarray) -> np.ndarray:
    """Fallback nội bộ: tạo bản đồ hướng gradient HOG tương thích chuẩn 256x256."""
    img_u8 = image_rgb if image_rgb.dtype == np.uint8 else np.clip(image_rgb, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    _, hog_img = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
    )
    hog_max = float(np.max(hog_img))
    if hog_max > 0.0:
        rescaled = exposure.rescale_intensity(hog_img, in_range=(0.0, hog_max), out_range=(0, 255))
        return np.clip(rescaled, 0, 255).astype(np.uint8)
    return np.zeros(gray.shape, dtype=np.uint8)


def generate_explainable_visuals(image_rgb: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Sinh 3 ảnh trực quan hóa (HSV, LBP, HOG) ưu tiên gọi hàm v2.0 từ `core.features.*`.

    Nếu hàm của module đặc trưng v2.0 chưa được merge, tự động fallback sang bản xem trước UI.
    """
    specs = (
        ("hsv", color_module, "visualize_hsv_histogram", _fallback_visualize_hsv),
        ("lbp", texture_module, "visualize_lbp", _fallback_visualize_lbp),
        ("hog", shape_module, "visualize_hog", _fallback_visualize_hog),
    )
    outputs: Dict[str, Dict[str, Any]] = {}
    for key, mod, fn_name, fallback_fn in specs:
        module_fn = getattr(mod, fn_name, None)
        if callable(module_fn):
            try:
                vis_raw = module_fn(image_rgb)
                outputs[key] = {
                    "image": _normalize_visual_output(vis_raw),
                    "is_fallback": False,
                }
                continue
            except Exception:
                pass
        outputs[key] = {
            "image": fallback_fn(image_rgb),
            "is_fallback": True,
        }
    return outputs


def check_late_fusion_availability(
    index_files: Optional[Dict[str, Path]] = None,
    metadata_file: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Any]]:
    """Kiểm tra động `MultiIndexLateFusion` (hoặc `LateFusionIndexer`) và 3 file `.faiss` riêng (HSV, LBP, HOG)."""
    late_cls = getattr(indexer_module, "MultiIndexLateFusion", None)
    if late_cls is None:
        late_cls = getattr(indexer_module, "LateFusionIndexer", None)
    files = index_files or LATE_FUSION_INDEX_FILES
    meta_path = Path(metadata_file or METADATA_FILE)

    missing_files: List[str] = []
    for key in ("hsv", "lbp", "hog"):
        path_val = files.get(key)
        if path_val is None:
            missing_files.append(f"cbir_{key}.faiss")
        elif not Path(path_val).exists():
            missing_files.append(Path(path_val).name)

    if late_cls is None:
        return (
            False,
            "Chế độ **Dynamic Late Fusion (v2.0)** chưa sẵn sàng vì lớp `MultiIndexLateFusion` "
            "(hoặc `LateFusionIndexer`) trong `core/indexing/indexer.py` chưa được merge từ nhánh "
            "`feat/v2-late-fusion-ann`. Vui lòng chuyển về chế độ **Thủ công (Early Fusion - v1.0)** "
            "hoặc hoàn tất merge.",
            None,
        )
    if missing_files or not meta_path.exists():
        missing_all = list(missing_files)
        if not meta_path.exists():
            missing_all.append(meta_path.name)
        missing_str = ", ".join(f"`{name}`" for name in missing_all)
        cls_name = getattr(late_cls, "__name__", "MultiIndexLateFusion")
        return (
            False,
            f"Đã phát hiện `{cls_name}` nhưng thiếu file chỉ mục **Late Fusion** trong `data/index/`: {missing_str}. "
            "Hãy chạy `python -m scripts.build_index --mode late` để tạo đủ 3 file "
            "`cbir_hsv.faiss`, `cbir_lbp.faiss`, `cbir_hog.faiss`.",
            None,
        )
    return True, "Sẵn sàng tìm kiếm **Dynamic Late Fusion (v2.0)** thời gian thực.", late_cls


def check_clip_availability(
    clip_index_file: Optional[Path] = None,
    metadata_file: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Any]]:
    """Kiểm tra động `core.features.deep.is_clip_available()` và `data/index/cbir_clip.faiss`."""
    clip_path = clip_index_file or CLIP_INDEX_FILE
    meta_path = metadata_file or METADATA_FILE

    try:
        deep_mod = importlib.import_module("core.features.deep")
    except Exception:
        return (
            False,
            "Chế độ **CLIP Text-to-Image (v2.0)** chưa khả dụng vì chưa có module `core/features/deep.py`. "
            "Hãy cài đặt `pip install -r requirements-dl.txt`, merge nhánh `feat/v2-deep-clip` "
            "và build file `data/index/cbir_clip.faiss`.",
            None,
        )

    is_avail_fn = getattr(deep_mod, "is_clip_available", None)
    try:
        clip_ready = bool(is_avail_fn()) if callable(is_avail_fn) else False
    except Exception:
        clip_ready = False

    if not clip_ready:
        return (
            False,
            "Thư viện Deep Learning cho **CLIP** chưa được cài đặt trên môi trường hiện tại. "
            "Vui lòng chạy `pip install -r requirements-dl.txt` và build `data/index/cbir_clip.faiss`.",
            None,
        )

    if not clip_path.exists() or not meta_path.exists():
        return (
            False,
            "CLIP đã sẵn sàng nhưng chưa tìm thấy file chỉ mục `data/index/cbir_clip.faiss` "
            "(hoặc `data/index/metadata.pkl`). Vui lòng chạy script lập chỉ mục CLIP để tạo `cbir_clip.faiss`.",
            None,
        )

    return True, "Sẵn sàng tìm kiếm ngữ nghĩa **CLIP Text-to-Image (v2.0)**.", deep_mod


def crop_image_by_ratio(
    image_rgb: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    target_size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Cắt vùng ảnh RGB theo tọa độ tỷ lệ [0.0..1.0] và resize về kích thước chuẩn `(256, 256)`."""
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise InvalidImageError("Ảnh đầu vào để cắt vùng phải là mảng RGB 3 chiều (H, W, 3).")
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if h <= 0 or w <= 0:
        raise InvalidImageError("Ảnh đầu vào rỗng, không thể cắt vùng.")

    coords = (float(x1), float(y1), float(x2), float(y2))
    if not all(np.isfinite(c) for c in coords):
        raise InvalidImageError("Tọa độ cắt vùng chứa giá trị không hữu hạn.")
    cx1, cy1, cx2, cy2 = coords
    if not (0.0 <= cx1 < cx2 <= 1.0 and 0.0 <= cy1 < cy2 <= 1.0):
        raise InvalidImageError(
            "Tọa độ cắt vùng không hợp lệ: yêu cầu 0 <= x1 < x2 <= 1 và 0 <= y1 < y2 <= 1."
        )

    px1 = max(0, min(w - 1, int(round(cx1 * w))))
    py1 = max(0, min(h - 1, int(round(cy1 * h))))
    px2 = max(px1 + 1, min(w, int(round(cx2 * w))))
    py2 = max(py1 + 1, min(h, int(round(cy2 * h))))

    cropped = image_rgb[py1:py2, px1:px2]
    if target_size is not None:
        resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(resized, dtype=np.uint8)
    return np.ascontiguousarray(cropped, dtype=np.uint8)


def draw_crop_preview(
    image_rgb: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> np.ndarray:
    """Vẽ khung chữ nhật xem trước vùng cắt bằng OpenCV lên bản sao ảnh RGB."""
    preview = np.array(image_rgb, dtype=np.uint8, copy=True)
    h, w = int(preview.shape[0]), int(preview.shape[1])
    if h <= 0 or w <= 0 or x2 <= x1 or y2 <= y1:
        return preview

    px1 = max(0, min(w - 1, int(round(float(x1) * w))))
    py1 = max(0, min(h - 1, int(round(float(y1) * h))))
    px2 = max(px1 + 1, min(w - 1, int(round(float(x2) * w)) - 1))
    py2 = max(py1 + 1, min(h - 1, int(round(float(y2) * h)) - 1))

    # Làm tối nhẹ phần ngoài vùng chọn để khung vật thể nổi bật hơn
    dimmed = (preview.astype(np.float32) * 0.45).astype(np.uint8)
    dimmed[py1 : py2 + 1, px1 : px2 + 1] = preview[py1 : py2 + 1, px1 : px2 + 1]
    thickness = max(2, int(round(min(h, w) / 90.0)))
    cv2.rectangle(dimmed, (px1, py1), (px2, py2), (46, 204, 113), thickness)
    return dimmed


def get_available_labels(indexer: Any) -> List[str]:
    """Lấy danh sách nhãn lớp duy nhất đã sắp xếp từ metadata của chỉ mục hiện tại."""
    if indexer is None:
        return []
    if not getattr(indexer, "metadata", None) and callable(getattr(indexer, "get_total_images", None)):
        indexer.get_total_images()
    labels = {
        str(item["label"]).strip()
        for item in getattr(indexer, "metadata", [])
        if isinstance(item, dict) and str(item.get("label", "")).strip()
    }
    return sorted(labels)


def supports_rerank(indexer: Any) -> bool:
    """Kiểm tra động xem phương thức `search` của indexer có hỗ trợ tham số `rerank` hay không."""
    search_fn = getattr(indexer, "search", None)
    if not callable(search_fn):
        return False
    try:
        return "rerank" in inspect.signature(search_fn).parameters
    except (TypeError, ValueError):
        return False


def search_with_indexer(
    indexer: Any,
    query_vector: np.ndarray,
    top_k: int,
    labels: Optional[Sequence[str]] = None,
    rerank: bool = False,
) -> List[Dict[str, Any]]:
    """Gọi `indexer.search(...)` an toàn theo chữ ký thực tế (hỗ trợ lọc `labels` và `rerank`)."""
    search_fn = getattr(indexer, "search")
    kwargs: Dict[str, Any] = {"top_k": top_k}
    try:
        params = inspect.signature(search_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if labels is not None and "labels" in params:
        kwargs["labels"] = list(labels)
    if rerank and "rerank" in params:
        kwargs["rerank"] = True
    return search_fn(query_vector, **kwargs)


def check_optional_v2_module(
    module_name: str,
    candidate_attrs: Tuple[str, ...] = (),
) -> Tuple[bool, Optional[Any], Optional[str]]:
    """Kiểm tra nạp động module mở rộng v2.0 (VD: `core.dedup`, `core.features.explain`)."""
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return False, None, None
    if not candidate_attrs:
        return True, mod, None
    for attr in candidate_attrs:
        if callable(getattr(mod, attr, None)):
            return True, mod, attr
    return False, None, None


def check_dedup_availability() -> Tuple[bool, Optional[Any], Optional[str]]:
    """Kiểm tra động module tách nền / lọc ảnh trùng lặp (Đợt 3 của Trang: `core/dedup.py`)."""
    return check_optional_v2_module(
        "core.dedup",
        ("deduplicate_results", "remove_duplicates", "find_duplicates", "remove_background"),
    )


def check_explain_heatmap_availability() -> Tuple[bool, Optional[Any], Optional[str]]:
    """Kiểm tra động module Heatmap giải thích / Composed Search (Đợt 3 của Mai: `core/features/explain.py`)."""
    return check_optional_v2_module(
        "core.features.explain",
        ("generate_similarity_heatmap", "explain_similarity", "compute_heatmap", "composed_search"),
    )


def run_svm_active_feedback(
    query_vector: np.ndarray,
    relevant_vectors: List[np.ndarray],
    irrelevant_vectors: List[np.ndarray],
    candidate_vectors: Optional[List[np.ndarray]] = None,
    top_k: int = 10,
    n_active_samples: int = 3,
) -> Dict[str, Any]:
    """Chạy một vòng phản hồi Linear SVM Active Learning (Đợt 3 của Sơn: `core/feedback/svm_rf.py`)."""
    if not relevant_vectors and not irrelevant_vectors:
        raise InvalidFeedbackError(
            "Linear SVM Active Learning cần chọn ít nhất 1 ảnh Relevant hoặc Irrelevant."
        )

    try:
        svm_mod = importlib.import_module("core.feedback.svm_rf")
    except Exception as exc:
        raise InvalidFeedbackError(
            "Module `core/feedback/svm_rf.py` chưa khả dụng để chạy Linear SVM Active Learning."
        ) from exc

    svm_fn = getattr(svm_mod, "svm_active_feedback_update", None)
    svm_cls = getattr(svm_mod, "LinearSVMFeedback", None)
    warning_msg: Optional[str] = None
    if not relevant_vectors or not irrelevant_vectors:
        warning_msg = (
            "Chưa chọn đủ cả 2 nhóm Relevant và Irrelevant — SVM đang dùng hướng phân tách dự phòng. "
            "Hãy đánh dấu thêm cả ảnh Phù hợp và Không phù hợp để Active Learning đạt hiệu quả cao nhất."
        )

    cand_mat = np.stack(candidate_vectors, axis=0) if candidate_vectors else None
    if callable(svm_fn):
        output = dict(
            svm_fn(
                query_vector=query_vector,
                relevant_vectors=relevant_vectors,
                irrelevant_vectors=irrelevant_vectors,
                candidate_vectors=cand_mat,
                top_k=top_k,
                n_active_samples=n_active_samples,
            )
        )
        output["warning"] = warning_msg
        return output

    if svm_cls is not None:
        model = svm_cls()
        model.fit(relevant_vectors, irrelevant_vectors, query_vector=query_vector)
        active_indices = (
            model.select_active_samples(cand_mat, n_samples=n_active_samples)
            if cand_mat is not None and len(cand_mat) > 0
            else []
        )
        return {
            "query_vector": model.get_query_vector(),
            "bias": float(getattr(model, "bias", 0.0)),
            "scores": None,
            "ranking": [],
            "active_query_indices": active_indices,
            "warning": warning_msg,
        }

    raise InvalidFeedbackError("Không tìm thấy `svm_active_feedback_update` hay `LinearSVMFeedback`.")


def add_image_to_dynamic_index(
    indexer: FaissIndexer,
    image_bytes: bytes,
    filename: str,
    label: str,
    index_path: Path = INDEX_FILE,
    metadata_path: Path = METADATA_FILE,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    upload_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Thêm 1 ảnh mới vào chỉ mục động `FaissIndexer` (và lưu xuống đĩa `.faiss` + `.pkl`)."""
    cleaned_label = str(label or "").strip()
    if not cleaned_label:
        raise CBIRError("Vui lòng nhập nhãn lớp (label) hợp lệ trước khi thêm ảnh vào chỉ mục.")

    img_rgb = load_and_preprocess_image(image_bytes, filename=filename)
    vec = extract_all_features(img_rgb, weights=weights)

    if indexer.index is None:
        # Đảm bảo chỉ mục mới bắt đầu sạch thay vì trộn danh mục ảnh mẫu dự phòng
        indexer.metadata = []
        next_id = 0
    else:
        next_id = max((int(item.get("image_id", -1)) for item in indexer.metadata), default=-1) + 1
    save_dir = Path(upload_dir or (Path(index_path).parent / "uploaded_images"))
    save_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename or f"upload_{next_id}.png").name
    ext = Path(safe_name).suffix.lower() or ".png"
    if ext not in SUPPORTED_EXTENSIONS:
        ext = ".png"
    stem = Path(safe_name).stem or f"image_{next_id}"
    target_img_path = save_dir / f"{next_id}_{stem}{ext}"
    target_img_path.write_bytes(image_bytes)

    new_meta = [
        {
            "image_id": next_id,
            "image_path": str(target_img_path),
            "label": cleaned_label,
        }
    ]
    indexer.add_vectors(vec.reshape(1, -1), new_meta)
    indexer.save_index(index_path, metadata_path)

    return {
        "image_id": next_id,
        "image_path": str(target_img_path),
        "label": cleaned_label,
        "total_images": indexer.get_total_images(),
    }


def remove_image_from_dynamic_index(
    indexer: FaissIndexer,
    image_id: int,
    index_path: Path = INDEX_FILE,
    metadata_path: Path = METADATA_FILE,
) -> Dict[str, Any]:
    """Xóa 1 ảnh theo `image_id` khỏi chỉ mục động `FaissIndexer` và lưu lại."""
    removed = indexer.remove_by_ids([int(image_id)])
    if removed > 0:
        indexer.save_index(index_path, metadata_path)
    return {
        "image_id": int(image_id),
        "removed": int(removed),
        "total_images": indexer.get_total_images(),
    }


def load_benchmark_artifacts(benchmark_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Đọc tự động các file bảng `.csv` và 4 biểu đồ `.png` trong `data/benchmark/` nếu tồn tại."""
    root = Path(benchmark_dir or BENCHMARK_DIR)
    csv_tables: Dict[str, List[Dict[str, str]]] = {}
    charts: List[Tuple[str, str, Path]] = []

    if root.exists() and root.is_dir():
        for csv_path in sorted(root.glob("*.csv")):
            try:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if rows:
                    csv_tables[csv_path.name] = rows
            except OSError:
                continue

        for filename, title in BENCHMARK_CHART_SPECS:
            chart_path = root / filename
            if chart_path.is_file():
                charts.append((filename, title, chart_path))

    return {
        "exists": bool(csv_tables or charts),
        "csv_tables": csv_tables,
        "charts": charts,
        "benchmark_dir": str(root),
    }


def _run_late_fusion_search(
    late_cls: Any,
    img_rgb: np.ndarray,
    weights_raw: Tuple[float, float, float],
    top_k: int,
    index_files: Optional[Dict[str, Path]] = None,
    metadata_file: Optional[Path] = None,
    labels: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Thực thi tìm kiếm Dynamic Late Fusion khi module v2.0 và 3 file chỉ mục đã sẵn sàng.

    Ưu tiên gọi đúng giao diện của `MultiIndexLateFusion` (`load_indices` và `search_late_fusion`),
    đồng thời giữ tương thích với `LateFusionIndexer` (`load_indexes`/`load_index` và `search`).
    """
    norm_weights = validate_weights(weights_raw)
    hsv_vec = color_module.extract_hsv_histogram(img_rgb)
    lbp_vec = texture_module.extract_lbp_features(img_rgb)
    hog_vec = shape_module.extract_hog_features(img_rgb)

    files = index_files or LATE_FUSION_INDEX_FILES
    hsv_path = Path(files["hsv"])
    lbp_path = Path(files["lbp"])
    hog_path = Path(files["hog"])
    meta_path = Path(metadata_file or METADATA_FILE)
    cache_key = (
        late_cls,
        str(hsv_path.resolve()),
        str(lbp_path.resolve()),
        str(hog_path.resolve()),
        str(meta_path.resolve()),
    )

    late_indexer = st.session_state.get("late_fusion_indexer")
    cached_key = st.session_state.get("late_fusion_indexer_key")
    if late_indexer is None or (cached_key is not None and cached_key != cache_key):
        late_indexer = late_cls()
        if callable(getattr(late_indexer, "load_indices", None)):
            late_indexer.load_indices(
                hsv_index_path=hsv_path,
                lbp_index_path=lbp_path,
                hog_index_path=hog_path,
                metadata_path=meta_path,
            )
        elif callable(getattr(late_indexer, "load_indexes", None)):
            late_indexer.load_indexes(
                hsv_index_path=hsv_path,
                lbp_index_path=lbp_path,
                hog_index_path=hog_path,
                metadata_path=meta_path,
            )
        elif callable(getattr(late_indexer, "load_index", None)):
            late_indexer.load_index(hsv_path.parent, meta_path)
        else:
            raise CBIRError(
                f"Lớp `{type(late_indexer).__name__}` không cung cấp phương thức nạp chỉ mục Late Fusion."
            )
        st.session_state["late_fusion_indexer"] = late_indexer
        st.session_state["late_fusion_indexer_key"] = cache_key

    search_late_fn = getattr(late_indexer, "search_late_fusion", None)
    if callable(search_late_fn):
        extra_kwargs: Dict[str, Any] = {}
        try:
            lf_params = inspect.signature(search_late_fn).parameters
        except (TypeError, ValueError):
            lf_params = {}
        if labels is not None and "labels" in lf_params:
            extra_kwargs["labels"] = list(labels)
        return search_late_fn(
            query_hsv=hsv_vec,
            query_lbp=lbp_vec,
            query_hog=hog_vec,
            weights=norm_weights,
            top_k=top_k,
            **extra_kwargs,
        )

    search_fn = getattr(late_indexer, "search", None)
    if not callable(search_fn):
        raise CBIRError(
            f"Lớp `{type(late_indexer).__name__}` không cung cấp phương thức tìm kiếm Late Fusion."
        )
    sig = inspect.signature(search_fn)
    params = sig.parameters
    extra_search_kwargs: Dict[str, Any] = {}
    if labels is not None and "labels" in params:
        extra_search_kwargs["labels"] = list(labels)
    if "query_vectors" in params:
        return search_fn(
            query_vectors={"hsv": hsv_vec, "lbp": lbp_vec, "hog": hog_vec},
            weights=norm_weights,
            top_k=top_k,
            **extra_search_kwargs,
        )
    if {"query_hsv", "query_lbp", "query_hog"}.issubset(params):
        return search_fn(
            query_hsv=hsv_vec,
            query_lbp=lbp_vec,
            query_hog=hog_vec,
            weights=norm_weights,
            top_k=top_k,
            **extra_search_kwargs,
        )
    return search_fn(hsv_vec, lbp_vec, hog_vec, weights=norm_weights, top_k=top_k, **extra_search_kwargs)


def _run_clip_search(
    deep_mod: Any,
    text_query: str,
    image_bytes: Optional[bytes],
    filename: Optional[str],
    top_k: int,
    labels: Optional[Sequence[str]] = None,
    rerank: bool = False,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]], str]:
    """Thực thi tìm kiếm CLIP theo mô tả văn bản hoặc ảnh truy vấn."""
    cleaned_text = text_query.strip()
    query_vec: Optional[np.ndarray] = None
    action_label = ""

    if cleaned_text:
        text_fn = (
            getattr(deep_mod, "extract_clip_text_features", None)
            or getattr(deep_mod, "encode_text", None)
            or getattr(deep_mod, "extract_text_features", None)
        )
        if not callable(text_fn):
            raise CBIRError("Module `core.features.deep` chưa cung cấp hàm mã hóa văn bản CLIP.")
        query_vec = np.asarray(text_fn(cleaned_text), dtype=np.float32).reshape(-1)
        action_label = f"CLIP Text-to-Image: '{cleaned_text}'"
    elif image_bytes is not None:
        img_fn = (
            getattr(deep_mod, "extract_clip_image_features", None)
            or getattr(deep_mod, "encode_image", None)
            or getattr(deep_mod, "extract_image_features", None)
        )
        if not callable(img_fn):
            raise CBIRError("Module `core.features.deep` chưa cung cấp hàm mã hóa ảnh CLIP.")
        img_rgb = load_and_preprocess_image(image_bytes, filename=filename)
        if crop_box is not None:
            img_rgb = crop_image_by_ratio(img_rgb, *crop_box)
        query_vec = np.asarray(img_fn(img_rgb), dtype=np.float32).reshape(-1)
        action_label = "CLIP Image-to-Image (Vòng 0)"
    else:
        raise CBIRError("Vui lòng nhập mô tả văn bản hoặc chọn ảnh truy vấn cho chế độ CLIP.")

    clip_indexer: Optional[FaissIndexer] = st.session_state.get("clip_indexer")
    if clip_indexer is None or clip_indexer.dimension != int(query_vec.shape[0]):
        clip_indexer = FaissIndexer(dimension=int(query_vec.shape[0]))
        clip_indexer.load_index(CLIP_INDEX_FILE, METADATA_FILE)
        st.session_state["clip_indexer"] = clip_indexer

    results = search_with_indexer(clip_indexer, query_vec, top_k=top_k, labels=labels, rerank=rerank)
    return query_vec, results, action_label


def run_pseudo_relevance_feedback(
    query_vector: np.ndarray,
    results: List[Dict[str, Any]],
    indexer: FaissIndexer,
    top_m: int = 3,
    rocchio_params: Tuple[float, float, float] = (1.0, 0.75, 0.15),
) -> Tuple[np.ndarray, int, bool]:
    """Chạy Pseudo-Relevance Feedback (PRF) với Top-M ảnh đầu tiên làm Relevant.

    Ưu tiên gọi `core.feedback.rocchio.pseudo_relevance_feedback(...)` nếu đã tồn tại;
    nếu chưa thì fallback trực tiếp sang `rocchio_update(...)`.

    Returns:
        Tuple `(new_query_vector, actual_m, used_fallback)`.
    """
    if not results:
        raise InvalidFeedbackError("Chưa có danh sách kết quả để thực hiện Pseudo-Relevance Feedback.")
    if query_vector is None:
        raise InvalidFeedbackError("Thiếu vector truy vấn hiện tại để cập nhật Pseudo-Relevance Feedback.")

    actual_m = max(1, min(int(top_m), len(results)))
    top_vectors = [indexer.get_vector_by_id(int(item["image_id"])) for item in results[:actual_m]]
    alpha, beta, gamma = rocchio_params

    prf_fn = getattr(rocchio_module, "pseudo_relevance_feedback", None)
    if callable(prf_fn):
        try:
            sig = inspect.signature(prf_fn)
            params = sig.parameters
            kwargs: Dict[str, Any] = {}
            if "alpha" in params:
                kwargs["alpha"] = alpha
            if "beta" in params:
                kwargs["beta"] = beta
            if "gamma" in params:
                kwargs["gamma"] = gamma
            if "top_m" in params:
                kwargs["top_m"] = actual_m
            elif "top_k" in params:
                kwargs["top_k"] = actual_m

            if "top_vectors" in params:
                new_vec = prf_fn(query_vector=query_vector, top_vectors=top_vectors, **kwargs)
            elif "retrieved_vectors" in params:
                new_vec = prf_fn(query_vector=query_vector, retrieved_vectors=top_vectors, **kwargs)
            else:
                new_vec = prf_fn(query_vector, top_vectors, **kwargs)
            return np.asarray(new_vec, dtype=np.float32).reshape(-1), actual_m, False
        except CBIRError:
            raise
        except Exception:
            pass

    new_vec = rocchio_update(
        query_vector=query_vector,
        relevant_vectors=top_vectors,
        irrelevant_vectors=[],
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    return new_vec, actual_m, True


def _scan_corel1k_images() -> List[Path]:
    """Quét danh sách file ảnh hợp lệ (.jpg, .jpeg, .png) trong `data/full_dataset/`."""
    if not FULL_DATASET_DIR.exists():
        return []
    return sorted(
        p
        for p in FULL_DATASET_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _count_class_images_in_dataset(label: str) -> int:
    """Đếm số ảnh cùng thư mục lớp `label` trong `data/full_dataset/` (phục vụ Recall@K)."""
    if not label or not FULL_DATASET_DIR.exists():
        return 6
    class_dir = FULL_DATASET_DIR / label
    if class_dir.is_dir():
        count = sum(
            1
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if count > 0:
            return count
    return 6


def _init_session_state() -> None:
    """Khởi tạo toàn bộ các khóa trạng thái chuẩn trong `st.session_state`."""
    defaults: Dict[str, Any] = {
        "indexer": None,
        "late_fusion_indexer": None,
        "late_fusion_indexer_key": None,
        "clip_indexer": None,
        "is_real_index": False,
        "index_status_detail": "",
        "search_mode": SEARCH_MODE_EARLY_FUSION,
        "feedback_algo": FEEDBACK_ALGO_ROCCHIO,
        "class_filter": CLASS_FILTER_ALL,
        "enable_rerank": False,
        "crop_enabled": False,
        "svm_active_suggestions": [],
        "svm_feedback_notice": None,
        "clip_text_query": "",
        "query_image_bytes": None,
        "query_filename": None,
        "query_source_kind": None,  # "upload" | "sample" | "corel1k"
        "query_ground_truth_label": "",
        "last_uploaded_sig": None,
        "last_sample_selection": "(Không dùng ảnh mẫu)",
        "query_vector": None,
        "search_results": [],
        "prev_rank_map": {},
        "feedback_round": 0,
        "last_elapsed_ms": None,
        "last_action_label": "",
        "round_history": [],
        "explainable_cache": None,
        "eval_query_label": "",
        "eval_total_relevant": 6,
        "corel1k_notice": None,
        "mock_rounds_metrics": {
            0: {"precision": 0.58, "recall": 0.42, "map": 0.60},
            1: {"precision": 0.72, "recall": 0.56, "map": 0.74},
            2: {"precision": 0.83, "recall": 0.68, "map": 0.85},
        },
        "last_weights": DEFAULT_WEIGHTS,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_or_refresh_indexer(force_reload: bool = False) -> FaissIndexer:
    """Kiểm tra file FAISS Index thật và nạp `FaissIndexer` (fallback sang 6 ảnh mẫu nếu chưa có)."""
    if st.session_state["indexer"] is None or force_reload:
        indexer = FaissIndexer(dimension=FUSED_DIM)
        has_index_files = INDEX_FILE.exists() and METADATA_FILE.exists()
        if has_index_files:
            try:
                indexer.load_index(INDEX_FILE, METADATA_FILE)
                st.session_state["is_real_index"] = True
                st.session_state["index_status_detail"] = (
                    f"Đã nạp FAISS Index thật (`cbir.faiss` & `metadata.pkl`) — "
                    f"**{indexer.get_total_images()} ảnh**."
                )
            except CBIRError as exc:
                st.session_state["is_real_index"] = False
                st.session_state["index_status_detail"] = (
                    f"Không thể nạp FAISS Index ({exc.code}). Đang chạy chế độ dự phòng "
                    f"`data/sample_images/` (**{indexer.get_total_images()} ảnh mẫu**)."
                )
        else:
            st.session_state["is_real_index"] = False
            st.session_state["index_status_detail"] = (
                f"Chưa tìm thấy `data/index/cbir.faiss` và `metadata.pkl`. "
                f"Đang chạy chế độ dự phòng `data/sample_images/` (**{indexer.get_total_images()} ảnh mẫu**)."
            )
        st.session_state["indexer"] = indexer
        if force_reload:
            st.session_state["late_fusion_indexer"] = None
            st.session_state["late_fusion_indexer_key"] = None
            st.session_state["clip_indexer"] = None
    return st.session_state["indexer"]


def _reset_search_session() -> None:
    """Đặt lại kết quả tìm kiếm, bản đồ thứ hạng, thời gian đo và lịch sử vòng phản hồi."""
    st.session_state["query_vector"] = None
    st.session_state["search_results"] = []
    st.session_state["prev_rank_map"] = {}
    st.session_state["feedback_round"] = 0
    st.session_state["last_elapsed_ms"] = None
    st.session_state["last_action_label"] = ""
    st.session_state["round_history"] = []
    st.session_state["svm_active_suggestions"] = []
    st.session_state["svm_feedback_notice"] = None


def _record_round_snapshot(
    round_idx: int,
    elapsed_ms: float,
    results: List[Dict[str, Any]],
    n_relevant: int,
    n_irrelevant: int,
) -> None:
    """Ghi nhận 1 dòng lịch sử tiến triển (Vòng 0, 1, 2...) vào `st.session_state['round_history']`."""
    scores = [float(item.get("score", 0.0)) for item in results]
    avg_cosine = float(np.mean(scores)) if scores else 0.0
    retrieved_labels = [str(item.get("label", "unknown")) for item in results]

    gt_label = str(
        st.session_state.get("query_ground_truth_label")
        or st.session_state.get("eval_query_label")
        or ""
    ).strip()
    total_rel = max(1, int(st.session_state.get("eval_total_relevant", 6)))

    p_at_k: Optional[float] = None
    r_at_k: Optional[float] = None
    ap_val: Optional[float] = None

    if gt_label and retrieved_labels:
        try:
            k_val = len(retrieved_labels)
            p_at_k = precision_at_k(retrieved_labels, gt_label, k_val)
            r_at_k = recall_at_k(retrieved_labels, gt_label, total_rel, k_val)
            ap_val = average_precision(retrieved_labels, gt_label)
        except CBIRError:
            p_at_k, r_at_k, ap_val = None, None, None

    snapshot: Dict[str, Any] = {
        "round": round_idx,
        "elapsed_ms": elapsed_ms,
        "n_relevant": n_relevant,
        "n_irrelevant": n_irrelevant,
        "avg_cosine": avg_cosine,
        "precision_at_k": p_at_k,
        "recall_at_k": r_at_k,
        "ap": ap_val,
        "ground_truth_label": gt_label,
    }

    if round_idx == 0:
        st.session_state["round_history"] = [snapshot]
    else:
        history: List[Dict[str, Any]] = st.session_state.get("round_history", [])
        history = [entry for entry in history if entry["round"] != round_idx]
        history.append(snapshot)
        st.session_state["round_history"] = sorted(history, key=lambda item: item["round"])


def _render_explainable_panel(query_bytes: bytes, query_filename: Optional[str]) -> None:
    """Hiển thị khu vực Explainable CBIR (3 cột ngang: HSV, LBP, HOG) cạnh ảnh truy vấn."""
    with st.expander("Giải thích đặc trưng ảnh truy vấn (Explainable CBIR)", expanded=False):
        try:
            sig = hashlib.md5(query_bytes).hexdigest()
            cache = st.session_state.get("explainable_cache")
            if isinstance(cache, dict) and cache.get("sig") == sig:
                visuals = cache["visuals"]
            else:
                img_rgb = load_and_preprocess_image(query_bytes, filename=query_filename)
                visuals = generate_explainable_visuals(img_rgb)
                st.session_state["explainable_cache"] = {"sig": sig, "visuals": visuals}

            col_hsv, col_lbp, col_hog = st.columns(3)
            with col_hsv:
                st.markdown("**Biểu đồ màu HSV**")
                st.image(visuals["hsv"]["image"], width="stretch")
            with col_lbp:
                st.markdown("**Bản đồ kết cấu LBP**")
                st.image(visuals["lbp"]["image"], width="stretch")
            with col_hog:
                st.markdown("**Bản đồ hình dạng HOG**")
                st.image(visuals["hog"]["image"], width="stretch")

            if any(item.get("is_fallback", False) for item in visuals.values()):
                st.caption(
                    "(Bản xem trước UI — sẽ tự đồng bộ khi module đặc trưng v2.0 được merge)"
                )
        except CBIRError as exc:
            st.warning(f"Không thể tạo hình ảnh giải thích đặc trưng [{exc.code}]: {exc.message}")
        except Exception as exc:
            st.warning(f"Không thể hiển thị trực quan hóa đặc trưng: {exc}")


def _render_sidebar(
    indexer: FaissIndexer,
) -> Tuple[
    Tuple[float, float, float],
    int,
    Tuple[float, float, float],
    str,
    Optional[List[str]],
    bool,
]:
    """Hiển thị thanh bên cấu hình chế độ tìm kiếm, trọng số, Top-K, lọc metadata, Re-ranking, Rocchio và Index."""
    st.sidebar.title("Cấu hình CBIR")
    st.sidebar.caption("Nhóm 2 - 65HTTT | Đa phương tiện")

    # Thanh trạng thái Index rõ ràng (FAISS Index thật vs Dự phòng 6 ảnh mẫu)
    st.sidebar.subheader("Trạng thái Chỉ mục (Index)")
    if st.session_state["is_real_index"]:
        st.sidebar.success(st.session_state["index_status_detail"])
    else:
        st.sidebar.warning(st.session_state["index_status_detail"])

    if st.sidebar.button("Kiểm tra / Nạp lại Index", width="stretch"):
        _load_or_refresh_indexer(force_reload=True)
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("0. Chế độ tìm kiếm (v1.0 / v2.0)")
    search_mode = st.sidebar.radio(
        "Chế độ tìm kiếm",
        options=list(SEARCH_MODES),
        key="search_mode",
        help="Mặc định dùng Early Fusion (v1.0) để tương thích hoàn toàn với toàn bộ kiểm thử chuẩn.",
    )

    if search_mode == SEARCH_MODE_LATE_FUSION:
        late_ok, late_msg, _ = check_late_fusion_availability()
        if late_ok:
            st.sidebar.success(late_msg)
        else:
            st.sidebar.info(late_msg)
    elif search_mode == SEARCH_MODE_CLIP:
        clip_ok, clip_msg, _ = check_clip_availability()
        if clip_ok:
            st.sidebar.success(clip_msg)
        else:
            st.sidebar.info(clip_msg)

    st.sidebar.divider()
    st.sidebar.subheader("1. Trọng số đa đặc trưng")
    w_hsv = st.sidebar.slider("Màu sắc (HSV Histogram)", 0.0, 1.0, 0.40, 0.05)
    w_lbp = st.sidebar.slider("Kết cấu (LBP)", 0.0, 1.0, 0.30, 0.05)
    w_hog = st.sidebar.slider("Hình dạng (HOG)", 0.0, 1.0, 0.30, 0.05)

    weights_raw = (w_hsv, w_lbp, w_hog)
    try:
        norm_w = validate_weights(weights_raw)
        st.sidebar.info(
            f"Trọng số chuẩn hóa (BR03):\n"
            f"- HSV: `{norm_w[0]:.2f}` | LBP: `{norm_w[1]:.2f}` | HOG: `{norm_w[2]:.2f}`"
        )
    except CBIRError as exc:
        st.sidebar.error(f"{exc.code}: {exc.message}")

    st.sidebar.subheader("2. Tham số tìm kiếm")
    total_imgs = max(1, indexer.get_total_images())
    default_k = min(6, total_imgs)
    top_k = st.sidebar.slider(
        "Số lượng ảnh trả về (Top-K)",
        min_value=1,
        max_value=max(20, min(50, total_imgs)),
        value=default_k,
    )

    available_labels = get_available_labels(indexer)
    filter_options = [CLASS_FILTER_ALL] + available_labels
    if st.session_state.get("class_filter") not in filter_options:
        st.session_state["class_filter"] = CLASS_FILTER_ALL
    selected_class = st.sidebar.selectbox(
        "Lọc theo nhãn lớp (Metadata)",
        options=filter_options,
        key="class_filter",
        help="Lọc kết quả theo nhãn lớp sẵn có trong metadata chỉ mục (mặc định: Tất cả).",
    )
    selected_labels: Optional[List[str]] = (
        None if selected_class == CLASS_FILTER_ALL else [selected_class]
    )

    enable_rerank = False
    if supports_rerank(indexer):
        enable_rerank = st.sidebar.checkbox(
            "Bật Re-ranking chính xác (2 tầng)",
            key="enable_rerank",
            help="Tính lại Cosine Similarity chính xác trên tập ứng viên (hữu ích cho chỉ mục ANN/IVFPQ).",
        )

    with st.sidebar.expander("3. Tham số Rocchio (BR05)", expanded=False):
        alpha = st.number_input("Alpha (Truy vấn gốc)", min_value=0.0, max_value=2.0, value=1.0, step=0.05)
        beta = st.number_input("Beta (Ảnh Relevant)", min_value=0.0, max_value=2.0, value=0.75, step=0.05)
        gamma = st.number_input("Gamma (Ảnh Irrelevant)", min_value=0.0, max_value=2.0, value=0.15, step=0.05)

    st.sidebar.divider()
    st.sidebar.markdown(f"**Tổng số ảnh trong kho:** `{indexer.get_total_images()}`")
    st.sidebar.markdown(f"**Chế độ hiện tại:** `{search_mode}`")
    if selected_labels:
        st.sidebar.markdown(f"**Bộ lọc lớp:** `{selected_class}`")
    st.sidebar.markdown(f"**Vòng phản hồi hiện tại:** `Vòng {st.session_state['feedback_round']}`")
    if st.session_state["last_elapsed_ms"] is not None:
        st.sidebar.markdown(
            f"**Tốc độ gần nhất:** `{_format_duration(st.session_state['last_elapsed_ms'])}`"
        )

    if st.sidebar.button("Làm mới phiên tìm kiếm", width="stretch"):
        _reset_search_session()
        st.rerun()

    return (
        weights_raw,
        top_k,
        (float(alpha), float(beta), float(gamma)),
        search_mode,
        selected_labels,
        bool(enable_rerank),
    )


def _render_dynamic_index_panel(indexer: FaissIndexer, weights_raw: Tuple[float, float, float]) -> None:
    """Hiển thị khu vực quản trị chỉ mục động (Thêm / Xóa ảnh theo ID) với FaissIndexer."""
    with st.expander("Quản trị chỉ mục động (Thêm / Xóa ảnh)", expanded=False):
        st.caption(
            f"Tổng số ảnh hiện tại trong chỉ mục: **{indexer.get_total_images()}**. "
            "Thao tác thêm/xóa gọi trực tiếp `add_vectors()` / `remove_by_ids()` và lưu lại `data/index/`."
        )
        col_add, col_del = st.columns(2)

        with col_add:
            st.markdown("##### Thêm ảnh mới vào chỉ mục")
            new_img_file = st.file_uploader(
                "Chọn ảnh mới (JPG/PNG)",
                type=["jpg", "jpeg", "png"],
                key="dynamic_add_file",
            )
            new_img_label = st.text_input(
                "Nhãn lớp (Label) cho ảnh mới",
                key="dynamic_add_label",
                placeholder="Ví dụ: flowers, buses, custom...",
            )
            if st.button("Thêm ảnh vào chỉ mục", key="btn_dynamic_add", width="stretch"):
                if new_img_file is None:
                    st.warning("Vui lòng chọn một file ảnh JPG/PNG trước khi thêm.")
                else:
                    try:
                        valid_w = validate_weights(weights_raw)
                    except CBIRError:
                        valid_w = DEFAULT_WEIGHTS
                    try:
                        added_info = add_image_to_dynamic_index(
                            indexer=indexer,
                            image_bytes=new_img_file.getvalue(),
                            filename=new_img_file.name,
                            label=new_img_label,
                            index_path=INDEX_FILE,
                            metadata_path=METADATA_FILE,
                            weights=valid_w,
                        )
                        st.session_state["is_real_index"] = True
                        st.session_state["index_status_detail"] = (
                            f"Đã nạp FAISS Index thật (`cbir.faiss` & `metadata.pkl`) — "
                            f"**{added_info['total_images']} ảnh**."
                        )
                        st.session_state["late_fusion_indexer"] = None
                        st.session_state["late_fusion_indexer_key"] = None
                        st.success(
                            f"Đã thêm ảnh mới (ID={added_info['image_id']}, nhãn=`{added_info['label']}`). "
                            f"Tổng số ảnh: **{added_info['total_images']}**."
                        )
                        st.rerun()
                    except CBIRError as exc:
                        st.error(f"Lỗi [{exc.code}]: {exc.message}")

        with col_del:
            st.markdown("##### Xóa ảnh khỏi chỉ mục theo ID")
            existing_ids = [
                int(item["image_id"])
                for item in getattr(indexer, "metadata", [])
                if isinstance(item, dict) and "image_id" in item
            ]
            if existing_ids:
                st.caption(
                    f"Khoảng ID hiện có: `{min(existing_ids)}` → `{max(existing_ids)}` "
                    f"({len(existing_ids)} mục)."
                )
            delete_id = st.number_input(
                "Nhập `image_id` cần xóa",
                min_value=0,
                step=1,
                value=existing_ids[-1] if existing_ids else 0,
                key="dynamic_remove_id",
            )
            if st.button("Xóa ảnh khỏi chỉ mục", key="btn_dynamic_remove", width="stretch"):
                try:
                    removed_info = remove_image_from_dynamic_index(
                        indexer=indexer,
                        image_id=int(delete_id),
                        index_path=INDEX_FILE,
                        metadata_path=METADATA_FILE,
                    )
                    if removed_info["removed"] == 0:
                        st.warning(f"Không tìm thấy ảnh có `image_id={int(delete_id)}` trong chỉ mục.")
                    else:
                        st.session_state["index_status_detail"] = (
                            f"Đã nạp FAISS Index thật (`cbir.faiss` & `metadata.pkl`) — "
                            f"**{removed_info['total_images']} ảnh**."
                        )
                        st.session_state["late_fusion_indexer"] = None
                        st.session_state["late_fusion_indexer_key"] = None
                        st.success(
                            f"Đã xóa ảnh `image_id={int(delete_id)}`. "
                            f"Tổng số ảnh còn lại: **{removed_info['total_images']}**."
                        )
                        st.rerun()
                except CBIRError as exc:
                    st.error(f"Lỗi [{exc.code}]: {exc.message}")


def _render_search_tab(
    indexer: FaissIndexer,
    weights_raw: Tuple[float, float, float],
    top_k: int,
    rocchio_params: Tuple[float, float, float],
    search_mode: str = SEARCH_MODE_EARLY_FUSION,
    selected_labels: Optional[List[str]] = None,
    enable_rerank: bool = False,
) -> None:
    """Tab 1: Tải ảnh / chọn ngẫu nhiên Corel-1K, Crop-to-Search, Explainable CBIR, tìm kiếm và phản hồi Rocchio/SVM/PRF."""
    st.subheader("Chọn ảnh truy vấn (Hỗ trợ JPG, JPEG, PNG - tối đa 10MB)")

    # Ô nhập mô tả văn bản khi bật chế độ CLIP Text-to-Image (v2.0)
    clip_text_query = ""
    if search_mode == SEARCH_MODE_CLIP:
        clip_ok, clip_msg, clip_mod = check_clip_availability()
        clip_text_query = st.text_input(
            "Mô tả văn bản tìm kiếm (CLIP Text-to-Image)",
            key="clip_text_query",
            placeholder="Ví dụ: a red bus on the street, elephants on grass, beach sunset...",
            help="Nhập mô tả bằng tiếng Anh (hoặc chọn ảnh bên dưới) để tìm kiếm trong không gian vector CLIP.",
        )
        if not clip_ok:
            st.info(clip_msg)
        else:
            if st.button("Tìm kiếm bằng văn bản CLIP (Vòng 0)", type="primary"):
                try:
                    t_start = time.perf_counter()
                    q_vec, results, action_label = _run_clip_search(
                        deep_mod=clip_mod,
                        text_query=clip_text_query,
                        image_bytes=st.session_state.get("query_image_bytes"),
                        filename=st.session_state.get("query_filename"),
                        top_k=top_k,
                        labels=selected_labels,
                        rerank=enable_rerank,
                    )
                    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                    st.session_state["query_vector"] = q_vec
                    st.session_state["search_results"] = results
                    st.session_state["prev_rank_map"] = {}
                    st.session_state["feedback_round"] = 0
                    st.session_state["last_elapsed_ms"] = elapsed_ms
                    st.session_state["last_action_label"] = action_label
                    _record_round_snapshot(0, elapsed_ms, results, 0, 0)
                    st.success(
                        f"Tìm thấy {len(results)} ảnh theo CLIP trong **{_format_duration(elapsed_ms)}** (Vòng 0)."
                    )
                except CBIRError as exc:
                    st.error(f"Lỗi [{exc.code}]: {exc.message}")
                except Exception as exc:
                    st.error(f"Không thể thực thi tìm kiếm CLIP: {exc}")
    elif search_mode == SEARCH_MODE_LATE_FUSION:
        late_ok, late_msg, _ = check_late_fusion_availability()
        if late_ok:
            st.info(
                "Đang bật **Dynamic Late Fusion (v2.0)** — điều chỉnh trọng số HSV/LBP/HOG ở thanh bên "
                "để tính lại xếp hạng thời gian thực trên 3 chỉ mục riêng."
            )
        else:
            st.info(late_msg)

    col_upload, col_sample, col_random = st.columns([2, 1.3, 1.3])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Tải ảnh truy vấn từ máy tính",
            type=["jpg", "jpeg", "png"],
            help="Ảnh sẽ được chuẩn hóa về RGB 256x256 trước khi trích xuất đặc trưng.",
        )

    sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.png")) if SAMPLE_IMAGES_DIR.exists() else []
    with col_sample:
        sample_names = ["(Không dùng ảnh mẫu)"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Hoặc chọn nhanh ảnh mẫu:", sample_names)

    with col_random:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        random_corel_clicked = st.button(
            "Chọn ngẫu nhiên 1 ảnh từ Corel-1K",
            width="stretch",
            help="Quét ảnh trong data/full_dataset/ và chọn ngẫu nhiên 1 ảnh kèm nhãn lớp.",
        )

    # Xử lý nút chọn ngẫu nhiên Corel-1K (ưu tiên cao nhất khi vừa bấm)
    if random_corel_clicked:
        corel_images = _scan_corel1k_images()
        if not corel_images:
            st.session_state["corel1k_notice"] = (
                "Thư mục `data/full_dataset/` hiện đang trống hoặc chưa tồn tại. "
                "Vui lòng giải nén bộ dữ liệu **Corel-1K** theo cấu trúc "
                "`data/full_dataset/<ten_lop>/*.jpg` rồi bấm lại nút này."
            )
        else:
            chosen_path = random.choice(corel_images)
            class_label = (
                chosen_path.parent.name
                if chosen_path.parent != FULL_DATASET_DIR
                else chosen_path.stem.split("_")[-1]
            )
            st.session_state["query_image_bytes"] = chosen_path.read_bytes()
            st.session_state["query_filename"] = chosen_path.name
            st.session_state["query_source_kind"] = "corel1k"
            st.session_state["query_ground_truth_label"] = class_label
            st.session_state["eval_query_label"] = class_label
            st.session_state["eval_total_relevant"] = _count_class_images_in_dataset(class_label)
            st.session_state["corel1k_notice"] = None
            _reset_search_session()
            st.rerun()

    # Xử lý upload mới (chỉ cập nhật khi người dùng thực sự chọn file mới)
    if uploaded_file is not None:
        upload_sig = (uploaded_file.name, uploaded_file.size)
        if upload_sig != st.session_state["last_uploaded_sig"]:
            st.session_state["last_uploaded_sig"] = upload_sig
            st.session_state["query_image_bytes"] = uploaded_file.getvalue()
            st.session_state["query_filename"] = uploaded_file.name
            st.session_state["query_source_kind"] = "upload"
            st.session_state["query_ground_truth_label"] = ""
            st.session_state["corel1k_notice"] = None
    else:
        st.session_state["last_uploaded_sig"] = None

    # Xử lý chọn ảnh mẫu mới (chỉ cập nhật khi dropdown thay đổi)
    if selected_sample != st.session_state["last_sample_selection"]:
        st.session_state["last_sample_selection"] = selected_sample
        if selected_sample != "(Không dùng ảnh mẫu)":
            sample_path = SAMPLE_IMAGES_DIR / selected_sample
            if sample_path.exists():
                sample_label = sample_path.stem.split("_")[-1]
                st.session_state["query_image_bytes"] = sample_path.read_bytes()
                st.session_state["query_filename"] = sample_path.name
                st.session_state["query_source_kind"] = "sample"
                st.session_state["query_ground_truth_label"] = sample_label
                st.session_state["eval_query_label"] = sample_label
                st.session_state["eval_total_relevant"] = max(1, len(sample_files))
                st.session_state["corel1k_notice"] = None

    if st.session_state.get("corel1k_notice"):
        st.info(st.session_state["corel1k_notice"])

    # Khu vực xem trước ảnh truy vấn, khung Explainable CBIR & nút tìm kiếm Vòng 0
    if st.session_state["query_image_bytes"] is not None:
        col_preview, col_action = st.columns([1, 2])
        gt_label = st.session_state.get("query_ground_truth_label", "")
        source_kind = st.session_state.get("query_source_kind", "")

        caption_text = f"Ảnh truy vấn: {st.session_state['query_filename']}"
        if gt_label:
            caption_text += f" | Nhãn lớp: {gt_label}"

        # Tùy chọn Crop-to-Search (mặc định Tắt để tương thích 100% v1.0)
        crop_box: Optional[Tuple[float, float, float, float]] = None
        crop_valid = True
        with col_action:
            crop_enabled = st.checkbox(
                "Cắt vùng ảnh truy vấn (Crop-to-Search)",
                key="crop_enabled",
                help="Bật để khoanh vùng vật thể cần tìm bằng 4 thanh trượt tọa độ tỷ lệ (%).",
            )
            if crop_enabled:
                c_x1, c_x2 = st.columns(2)
                c_y1, c_y2 = st.columns(2)
                x1_pct = c_x1.slider("X bắt đầu (%)", 0, 99, 10, 1, key="crop_x1_pct")
                x2_pct = c_x2.slider("X kết thúc (%)", 1, 100, 90, 1, key="crop_x2_pct")
                y1_pct = c_y1.slider("Y bắt đầu (%)", 0, 99, 10, 1, key="crop_y1_pct")
                y2_pct = c_y2.slider("Y kết thúc (%)", 1, 100, 90, 1, key="crop_y2_pct")
                if x2_pct <= x1_pct or y2_pct <= y1_pct:
                    crop_valid = False
                    st.warning("Tọa độ kết thúc phải lớn hơn tọa độ bắt đầu (X kết thúc > X bắt đầu, Y kết thúc > Y bắt đầu).")
                else:
                    crop_box = (x1_pct / 100.0, y1_pct / 100.0, x2_pct / 100.0, y2_pct / 100.0)

        with col_preview:
            if crop_enabled and crop_box is not None:
                try:
                    preview_rgb = load_and_preprocess_image(
                        st.session_state["query_image_bytes"],
                        filename=st.session_state["query_filename"],
                    )
                    boxed_rgb = draw_crop_preview(preview_rgb, *crop_box)
                    st.image(
                        boxed_rgb,
                        caption=f"{caption_text} (Vùng cắt)",
                        width=220,
                    )
                except CBIRError:
                    st.image(
                        st.session_state["query_image_bytes"],
                        caption=caption_text,
                        width=220,
                    )
            else:
                st.image(
                    st.session_state["query_image_bytes"],
                    caption=caption_text,
                    width=220,
                )
        with col_action:
            if source_kind == "corel1k" and gt_label:
                st.success(
                    f"Nguồn ảnh: **Corel-1K** (`data/full_dataset/{gt_label}/{st.session_state['query_filename']}`) — "
                    f"Đã tự động điền nhãn Ground-Truth **`{gt_label}`** sang tab Đánh giá."
                )
            elif source_kind == "sample" and gt_label:
                st.info(
                    f"Nguồn ảnh: **Ảnh mẫu** (`data/sample_images/{st.session_state['query_filename']}`) — "
                    f"Nhãn lớp: **`{gt_label}`**."
                )
            else:
                st.markdown(
                    "Nhấn nút bên dưới để trích xuất đa đặc trưng **(HSV + LBP + HOG)** "
                    "và truy vấn Top-K trên FAISS."
                )

            if st.button("Tìm kiếm ảnh tương tự (Vòng 0)", type="primary"):
                try:
                    if crop_enabled and not crop_valid:
                        raise InvalidImageError(
                            "Tọa độ cắt vùng không hợp lệ: X kết thúc phải lớn hơn X bắt đầu và Y kết thúc phải lớn hơn Y bắt đầu."
                        )
                    t_start = time.perf_counter()
                    if search_mode == SEARCH_MODE_LATE_FUSION:
                        late_ok, late_msg, late_cls = check_late_fusion_availability()
                        if not late_ok or late_cls is None:
                            st.info(late_msg)
                        else:
                            img_rgb = load_and_preprocess_image(
                                st.session_state["query_image_bytes"],
                                filename=st.session_state["query_filename"],
                            )
                            if crop_box is not None:
                                img_rgb = crop_image_by_ratio(img_rgb, *crop_box)
                            results = _run_late_fusion_search(
                                late_cls,
                                img_rgb,
                                weights_raw,
                                top_k,
                                labels=selected_labels,
                            )
                            query_vec = extract_all_features(img_rgb, weights=weights_raw)
                            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                            st.session_state["query_vector"] = query_vec
                            st.session_state["search_results"] = results
                            st.session_state["prev_rank_map"] = {}
                            st.session_state["feedback_round"] = 0
                            st.session_state["svm_active_suggestions"] = []
                            st.session_state["svm_feedback_notice"] = None
                            st.session_state["last_weights"] = weights_raw
                            st.session_state["last_elapsed_ms"] = elapsed_ms
                            st.session_state["last_action_label"] = "Dynamic Late Fusion (Vòng 0)"

                            _record_round_snapshot(0, elapsed_ms, results, 0, 0)
                            st.success(
                                f"Tìm thấy {len(results)} ảnh bằng **Dynamic Late Fusion** trong "
                                f"**{_format_duration(elapsed_ms)}** (Vòng 0)."
                            )
                    elif search_mode == SEARCH_MODE_CLIP:
                        clip_ok, clip_msg, clip_mod = check_clip_availability()
                        if not clip_ok or clip_mod is None:
                            st.info(clip_msg)
                        else:
                            query_vec, results, action_label = _run_clip_search(
                                deep_mod=clip_mod,
                                text_query=clip_text_query,
                                image_bytes=st.session_state["query_image_bytes"],
                                filename=st.session_state["query_filename"],
                                top_k=top_k,
                                labels=selected_labels,
                                rerank=enable_rerank,
                                crop_box=crop_box,
                            )
                            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                            st.session_state["query_vector"] = query_vec
                            st.session_state["search_results"] = results
                            st.session_state["prev_rank_map"] = {}
                            st.session_state["feedback_round"] = 0
                            st.session_state["svm_active_suggestions"] = []
                            st.session_state["svm_feedback_notice"] = None
                            st.session_state["last_elapsed_ms"] = elapsed_ms
                            st.session_state["last_action_label"] = action_label

                            _record_round_snapshot(0, elapsed_ms, results, 0, 0)
                            st.success(
                                f"Tìm thấy {len(results)} ảnh bằng **CLIP** trong "
                                f"**{_format_duration(elapsed_ms)}** (Vòng 0)."
                            )
                    else:
                        # Chế độ mặc định v1.0: Thủ công (Early Fusion - v1.0)
                        img_rgb = load_and_preprocess_image(
                            st.session_state["query_image_bytes"],
                            filename=st.session_state["query_filename"],
                        )
                        if crop_box is not None:
                            img_rgb = crop_image_by_ratio(img_rgb, *crop_box)
                        query_vec = extract_all_features(img_rgb, weights=weights_raw)
                        results = search_with_indexer(
                            indexer,
                            query_vec,
                            top_k=top_k,
                            labels=selected_labels,
                            rerank=enable_rerank,
                        )
                        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                        st.session_state["query_vector"] = query_vec
                        st.session_state["search_results"] = results
                        st.session_state["prev_rank_map"] = {}
                        st.session_state["feedback_round"] = 0
                        st.session_state["svm_active_suggestions"] = []
                        st.session_state["svm_feedback_notice"] = None
                        st.session_state["last_weights"] = weights_raw
                        st.session_state["last_elapsed_ms"] = elapsed_ms
                        st.session_state["last_action_label"] = (
                            "Tìm kiếm Crop-to-Search (Vòng 0)" if crop_box is not None else "Tìm kiếm ban đầu (Vòng 0)"
                        )

                        _record_round_snapshot(
                            round_idx=0,
                            elapsed_ms=elapsed_ms,
                            results=results,
                            n_relevant=0,
                            n_irrelevant=0,
                        )
                        st.success(
                            f"Tìm thấy {len(results)} ảnh tương tự trong **{_format_duration(elapsed_ms)}** (Vòng 0)."
                        )
                except CBIRError as exc:
                    st.error(f"Lỗi [{exc.code}]: {exc.message}")

        _render_explainable_panel(
            st.session_state["query_image_bytes"],
            st.session_state.get("query_filename"),
        )

        # Kiểm tra nạp động module mở rộng Đợt 3 của Trang (dedup) & Mai (explain heatmap)
        dedup_ok, _, _ = check_dedup_availability()
        explain_ok, _, _ = check_explain_heatmap_availability()
        if dedup_ok or explain_ok:
            st.caption(
                "Đã phát hiện module mở rộng v2.0 sẵn sàng: "
                + ", ".join(
                    name
                    for flag, name in ((dedup_ok, "`core/dedup.py`"), (explain_ok, "`core/features/explain.py`"))
                    if flag
                )
            )
    else:
        st.info(
            "Vui lòng tải lên một ảnh JPG/PNG, chọn ảnh mẫu, hoặc nhấn "
            "**Chọn ngẫu nhiên 1 ảnh từ Corel-1K** để bắt đầu tìm kiếm."
        )

    st.divider()

    # Hiển thị đồng hồ đo tốc độ (NFR01) & lưới ảnh kết quả
    results: List[Dict[str, Any]] = st.session_state.get("search_results", [])
    if not results:
        st.caption("Chưa có kết quả tìm kiếm. Hãy chọn ảnh truy vấn và nhấn 'Tìm kiếm ảnh tương tự (Vòng 0)'.")
        st.divider()
        _render_dynamic_index_panel(indexer, weights_raw)
        return

    current_round = st.session_state["feedback_round"]
    prev_rank_map: Dict[str, int] = st.session_state.get("prev_rank_map", {})
    elapsed_ms = st.session_state.get("last_elapsed_ms")
    avg_score = float(np.mean([float(item.get("score", 0.0)) for item in results]))
    svm_suggestions: List[int] = list(st.session_state.get("svm_active_suggestions", []))

    st.subheader(f"Kết quả tìm kiếm Top-{len(results)} (Vòng phản hồi: {current_round})")
    if st.session_state.get("svm_feedback_notice"):
        st.info(st.session_state["svm_feedback_notice"])
    if svm_suggestions:
        st.info(
            "Gợi ý **Active Learning (Uncertainty Sampling)** — các ảnh gần siêu phẳng SVM nên gán nhãn tiếp: "
            + ", ".join(f"`ID {img_id}`" for img_id in svm_suggestions)
        )

    # Thanh chỉ số hiệu năng & tốc độ ngay phía trên lưới kết quả (chứng minh NFR01 < 1.0s)
    m_round, m_speed, m_cosine, m_count = st.columns(4)
    m_round.metric("Vòng hiện tại", f"Vòng {current_round}")
    if elapsed_ms is not None:
        limit_ms = NFR01_SEARCH_LIMIT_MS if current_round == 0 else NFR01_ROCCHIO_LIMIT_MS
        nfr_badge = (
            f"Đạt NFR01 (< {limit_ms / 1000.0:.1f}s)"
            if elapsed_ms < limit_ms
            else f"Vượt NFR01 (>= {limit_ms / 1000.0:.1f}s)"
        )
        m_speed.metric(
            label="Thời gian xử lý",
            value=_format_duration(elapsed_ms),
            delta=nfr_badge,
            delta_color="normal" if elapsed_ms < limit_ms else "inverse",
        )
    else:
        m_speed.metric("Thời gian xử lý", "—")
    m_cosine.metric("Cosine TB (Top-K)", f"{avg_score:.4f}")
    m_count.metric("Số ảnh trả về", f"{len(results)}")

    st.caption(
        "Đánh dấu **Relevant (Phù hợp)** hoặc **Irrelevant (Không phù hợp)** trên từng ảnh, "
        "sau đó nhấn **Cập nhật tìm kiếm (Rocchio)** hoặc **Tinh chỉnh tự động (PRF)** để tinh chỉnh kết quả."
    )

    relevant_ids: List[int] = []
    irrelevant_ids: List[int] = []
    conflict_ids: List[int] = []

    cols_per_row = 3
    for row_start in range(0, len(results), cols_per_row):
        row_items = results[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, (col, item) in enumerate(zip(cols, row_items)):
            rank = row_start + offset + 1
            with col:
                img_path = Path(item["image_path"])
                if img_path.exists():
                    st.image(str(img_path), width="stretch")
                else:
                    st.warning(f"Không tìm thấy file ảnh: {img_path.name}")

                if current_round >= 1:
                    badge = compute_rank_delta(item["image_id"], rank, prev_rank_map)
                    badge_html = format_rank_delta_badge_html(badge)
                    st.markdown(
                        f"**#{rank}** {badge_html} | Nhãn: `{item['label']}` | Điểm: `{float(item['score']):.4f}`",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"**#{rank}** | Nhãn: `{item['label']}` | Điểm: `{float(item['score']):.4f}`"
                    )

                key_prefix = f"r{current_round}_img{item['image_id']}_{rank}"
                is_rel = st.checkbox("Relevant (Phù hợp)", key=f"rel_{key_prefix}")
                is_irrel = st.checkbox("Irrelevant (Không phù hợp)", key=f"irrel_{key_prefix}")

                if is_rel and is_irrel:
                    conflict_ids.append(int(item["image_id"]))
                elif is_rel:
                    relevant_ids.append(int(item["image_id"]))
                elif is_irrel:
                    irrelevant_ids.append(int(item["image_id"]))

    st.divider()
    max_prf_m = max(1, len(results))
    if "prf_top_m" in st.session_state and int(st.session_state["prf_top_m"]) > max_prf_m:
        st.session_state["prf_top_m"] = max_prf_m

    feedback_algo = st.radio(
        "Thuật toán phản hồi tương tác",
        options=list(FEEDBACK_ALGOS),
        horizontal=True,
        key="feedback_algo",
        help="Mặc định dùng Rocchio (v1.0). Có thể chuyển sang Linear SVM Active Learning (v2.0).",
    )
    update_btn_label = (
        "Cập nhật tìm kiếm (Rocchio)"
        if feedback_algo == FEEDBACK_ALGO_ROCCHIO
        else "Cập nhật tìm kiếm (SVM Active Learning)"
    )

    col_btn, col_prf_m, col_prf_btn, col_info = st.columns([1.3, 0.8, 1.3, 1.2])
    with col_btn:
        update_clicked = st.button(update_btn_label, type="primary", width="stretch")
    with col_prf_m:
        prf_top_m = st.number_input(
            "Top-M (PRF)",
            min_value=1,
            max_value=max_prf_m,
            value=min(3, max_prf_m),
            step=1,
            key="prf_top_m",
            label_visibility="collapsed",
            help="Số lượng ảnh Top-M đầu tiên được dùng tự động làm Relevant cho PRF.",
        )
    with col_prf_btn:
        prf_clicked = st.button(
            f"Tinh chỉnh tự động (PRF Top-{int(prf_top_m)})",
            width="stretch",
            help="Pseudo-Relevance Feedback: tự động chọn Top-M ảnh đầu làm Relevant và cập nhật Rocchio.",
        )
    with col_info:
        st.write(f"Đang chọn: **{len(relevant_ids)} Relevant**, **{len(irrelevant_ids)} Irrelevant**")

    active_indexer = (
        st.session_state["clip_indexer"]
        if search_mode == SEARCH_MODE_CLIP and st.session_state.get("clip_indexer") is not None
        else indexer
    )

    if update_clicked:
        try:
            if conflict_ids:
                raise InvalidFeedbackError(
                    f"Các ảnh có ID {conflict_ids} đang bị tích đồng thời cả Relevant và Irrelevant (vi phạm BR04)."
                )

            q_vec: np.ndarray = st.session_state["query_vector"]
            alpha, beta, gamma = rocchio_params

            t_start = time.perf_counter()
            rel_vecs = [active_indexer.get_vector_by_id(img_id) for img_id in relevant_ids]
            irrel_vecs = [active_indexer.get_vector_by_id(img_id) for img_id in irrelevant_ids]

            if feedback_algo == FEEDBACK_ALGO_SVM:
                cand_ids = [int(item["image_id"]) for item in results]
                cand_vecs = [active_indexer.get_vector_by_id(img_id) for img_id in cand_ids]
                svm_out = run_svm_active_feedback(
                    query_vector=q_vec,
                    relevant_vectors=rel_vecs,
                    irrelevant_vectors=irrel_vecs,
                    candidate_vectors=cand_vecs,
                    top_k=top_k,
                    n_active_samples=min(3, len(cand_ids)),
                )
                new_query_vec = svm_out["query_vector"]
                active_indices = svm_out.get("active_query_indices", [])
                st.session_state["svm_active_suggestions"] = [
                    cand_ids[idx] for idx in active_indices if 0 <= idx < len(cand_ids)
                ]
                st.session_state["svm_feedback_notice"] = svm_out.get("warning")
                action_prefix = "Cập nhật Linear SVM Active Learning"
            else:
                new_query_vec = rocchio_update(
                    query_vector=q_vec,
                    relevant_vectors=rel_vecs,
                    irrelevant_vectors=irrel_vecs,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )
                st.session_state["svm_active_suggestions"] = []
                st.session_state["svm_feedback_notice"] = None
                action_prefix = "Cập nhật Rocchio"

            new_results = search_with_indexer(
                active_indexer,
                new_query_vec,
                top_k=top_k,
                labels=selected_labels,
                rerank=enable_rerank,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            next_round = current_round + 1
            st.session_state["prev_rank_map"] = build_rank_map(results)
            st.session_state["query_vector"] = new_query_vec
            st.session_state["search_results"] = new_results
            st.session_state["feedback_round"] = next_round
            st.session_state["last_elapsed_ms"] = elapsed_ms
            st.session_state["last_action_label"] = f"{action_prefix} (Vòng {next_round})"

            _record_round_snapshot(
                round_idx=next_round,
                elapsed_ms=elapsed_ms,
                results=new_results,
                n_relevant=len(relevant_ids),
                n_irrelevant=len(irrelevant_ids),
            )
            st.rerun()
        except CBIRError as exc:
            st.error(f"Lỗi [{exc.code}]: {exc.message}")

    if prf_clicked:
        try:
            q_vec = st.session_state.get("query_vector")
            t_start = time.perf_counter()
            new_query_vec, actual_m, _ = run_pseudo_relevance_feedback(
                query_vector=q_vec,
                results=results,
                indexer=active_indexer,
                top_m=int(prf_top_m),
                rocchio_params=rocchio_params,
            )
            new_results = search_with_indexer(
                active_indexer,
                new_query_vec,
                top_k=top_k,
                labels=selected_labels,
                rerank=enable_rerank,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            next_round = current_round + 1
            st.session_state["prev_rank_map"] = build_rank_map(results)
            st.session_state["query_vector"] = new_query_vec
            st.session_state["search_results"] = new_results
            st.session_state["feedback_round"] = next_round
            st.session_state["svm_active_suggestions"] = []
            st.session_state["svm_feedback_notice"] = None
            st.session_state["last_elapsed_ms"] = elapsed_ms
            st.session_state["last_action_label"] = f"PRF tự động Top-{actual_m} (Vòng {next_round})"

            _record_round_snapshot(
                round_idx=next_round,
                elapsed_ms=elapsed_ms,
                results=new_results,
                n_relevant=actual_m,
                n_irrelevant=0,
            )
            st.rerun()
        except CBIRError as exc:
            st.error(f"Lỗi [{exc.code}]: {exc.message}")

    st.divider()
    _render_dynamic_index_panel(indexer, weights_raw)


def _render_evaluation_tab() -> None:
    """Tab 2: Đánh giá Precision@K, Recall@K, AP, mAP, bảng tiến triển Rocchio và biểu đồ Matplotlib."""
    st.subheader("Đánh giá hiệu năng hệ thống (Precision@K, Recall@K, AP, mAP)")
    st.caption(
        "Kết nối trực tiếp với module `evaluation/metrics.py` và dữ liệu lịch sử từng vòng phản hồi "
        "lưu trong `st.session_state`."
    )

    results: List[Dict[str, Any]] = st.session_state.get("search_results", [])
    retrieved_labels = [str(item.get("label", "unknown")) for item in results] or [
        "red",
        "red",
        "green",
        "blue",
        "yellow",
        "cyan",
    ]

    if not st.session_state.get("eval_query_label"):
        st.session_state["eval_query_label"] = retrieved_labels[0]

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        query_label = st.text_input("Nhãn Ground-Truth truy vấn", key="eval_query_label")
    with col_cfg2:
        eval_k = st.number_input(
            "Giá trị K đánh giá",
            min_value=1,
            max_value=max(50, len(retrieved_labels)),
            value=len(retrieved_labels),
        )
    with col_cfg3:
        total_rel = st.number_input(
            "Tổng ảnh cùng lớp trong kho",
            min_value=1,
            max_value=10000,
            key="eval_total_relevant",
        )

    try:
        p_at_k = precision_at_k(retrieved_labels, query_label, int(eval_k))
        r_at_k = recall_at_k(retrieved_labels, query_label, int(total_rel), int(eval_k))
        ap_val = average_precision(retrieved_labels, query_label)
        map_val = mean_average_precision([retrieved_labels], [query_label])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Precision@{int(eval_k)}", f"{p_at_k:.2%}")
        m2.metric(f"Recall@{int(eval_k)}", f"{r_at_k:.2%}")
        m3.metric("Average Precision (AP)", f"{ap_val:.2%}")
        m4.metric("mAP (Toàn tập)", f"{map_val:.2%}")

        st.divider()
        st.markdown("#### Bảng theo dõi tiến triển các vòng Rocchio (Vòng 0 → Vòng N)")
        round_history: List[Dict[str, Any]] = st.session_state.get("round_history", [])

        if round_history:
            table_rows: List[Dict[str, Any]] = []
            for entry in round_history:
                r_idx = int(entry["round"])
                ms = float(entry["elapsed_ms"])
                limit_ms = NFR01_SEARCH_LIMIT_MS if r_idx == 0 else NFR01_ROCCHIO_LIMIT_MS
                table_rows.append(
                    {
                        "Vòng": f"Vòng {r_idx}",
                        "Thời gian xử lý": _format_duration(ms),
                        "NFR01": "Đạt" if ms < limit_ms else "Chưa đạt",
                        "Relevant đã chọn": int(entry["n_relevant"]),
                        "Irrelevant đã chọn": int(entry["n_irrelevant"]),
                        "Cosine TB (Top-K)": round(float(entry["avg_cosine"]), 4),
                        "Precision@K": (
                            f"{entry['precision_at_k']:.2%}"
                            if entry["precision_at_k"] is not None
                            else "—"
                        ),
                        "Recall@K": (
                            f"{entry['recall_at_k']:.2%}"
                            if entry["recall_at_k"] is not None
                            else "—"
                        ),
                        "AP": f"{entry['ap']:.2%}" if entry["ap"] is not None else "—",
                    }
                )
            st.dataframe(table_rows, width="stretch", hide_index=True)
            st.download_button(
                label="Tải bảng lịch sử các vòng (.csv)",
                data=_round_history_to_csv_bytes(table_rows),
                file_name="cbir_round_history.csv",
                mime="text/csv",
                key="download_round_history_csv",
            )
        else:
            st.info(
                "Chưa có lịch sử tìm kiếm trong phiên hiện tại. Hãy chạy **Tìm kiếm ảnh tương tự (Vòng 0)** "
                "và thử nhấn **Cập nhật tìm kiếm (Rocchio)** ở tab 1 để ghi nhận tiến triển qua từng vòng."
            )

        st.divider()
        st.markdown("#### Biểu đồ tiến triển hiệu năng qua các vòng Relevance Feedback (Rocchio)")

        chart_rounds_metrics: Dict[int, Dict[str, float]] = {}
        for entry in round_history:
            if (
                entry.get("precision_at_k") is not None
                and entry.get("recall_at_k") is not None
                and entry.get("ap") is not None
            ):
                chart_rounds_metrics[int(entry["round"])] = {
                    "precision": float(entry["precision_at_k"]),
                    "recall": float(entry["recall_at_k"]),
                    "map": float(entry["ap"]),
                }

        if not chart_rounds_metrics:
            st.caption("Đang hiển thị biểu đồ với dữ liệu mô phỏng mặc định (chưa có vòng đánh giá có nhãn Ground-Truth).")
            chart_rounds_metrics = st.session_state["mock_rounds_metrics"]

        fig = evaluate_feedback_rounds(chart_rounds_metrics)
        png_bytes = _figure_to_png_bytes(fig)
        st.pyplot(fig)
        plt.close(fig)
        st.download_button(
            label="Tải biểu đồ đánh giá (.png)",
            data=png_bytes,
            file_name="cbir_evaluation_chart.png",
            mime="image/png",
            key="download_eval_chart_png",
        )
    except CBIRError as exc:
        st.error(f"Lỗi đánh giá [{exc.code}]: {exc.message}")

    st.divider()
    st.markdown("#### Kết quả Benchmark Corel-1K (v2.0)")
    benchmark_data = load_benchmark_artifacts()
    if not benchmark_data["exists"]:
        st.info(
            "Chưa tìm thấy dữ liệu benchmark trong `data/benchmark/`. "
            "Hãy chạy script benchmark Corel-1K để tạo bảng `.csv` và các biểu đồ `.png`."
        )
        return

    csv_tables: Dict[str, List[Dict[str, str]]] = benchmark_data["csv_tables"]
    if "benchmark_summary.csv" in csv_tables:
        st.markdown("**Bảng tổng hợp hiệu năng (`benchmark_summary.csv`)**")
        st.dataframe(csv_tables["benchmark_summary.csv"], width="stretch", hide_index=True)

    for csv_name, rows in csv_tables.items():
        if csv_name == "benchmark_summary.csv":
            continue
        with st.expander(f"Chi tiết bảng `{csv_name}` ({len(rows)} dòng)", expanded=False):
            st.dataframe(rows, width="stretch", hide_index=True)

    charts: List[Tuple[str, str, Path]] = benchmark_data["charts"]
    if charts:
        st.markdown("**Biểu đồ phân tích Benchmark Corel-1K**")
        for idx in range(0, len(charts), 2):
            row_charts = charts[idx : idx + 2]
            cols = st.columns(2)
            for col, (filename, title, chart_path) in zip(cols, row_charts):
                with col:
                    st.markdown(f"**{title}**")
                    st.image(str(chart_path), caption=filename, width="stretch")


def main() -> None:
    """Điểm khởi chạy chính của ứng dụng Streamlit CBIR."""
    st.set_page_config(
        page_title="CBIR Đa Đặc Trưng & Relevance Feedback - Nhóm 2",
        page_icon="🔍",
        layout="wide",
    )
    _init_session_state()
    indexer = _load_or_refresh_indexer()

    st.title("Hệ thống Tìm kiếm Ảnh Tương tự theo Nội dung (CBIR)")
    st.markdown(
        "**Đồ án môn Đa phương tiện — Nhóm 2 (65HTTT)** | "
        "Kết hợp đa đặc trưng **(HSV + LBP + HOG)**, lập chỉ mục **FAISS** và phản hồi tương tác **Rocchio / SVM**."
    )

    (
        weights_raw,
        top_k,
        rocchio_params,
        search_mode,
        selected_labels,
        enable_rerank,
    ) = _render_sidebar(indexer)

    tab_search, tab_eval = st.tabs(
        ["Tìm kiếm & Phản hồi tương tác (Rocchio)", "Đánh giá hệ thống (Precision/Recall/mAP)"]
    )
    with tab_search:
        _render_search_tab(
            indexer,
            weights_raw,
            top_k,
            rocchio_params,
            search_mode=search_mode,
            selected_labels=selected_labels,
            enable_rerank=enable_rerank,
        )
    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
