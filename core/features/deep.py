"""Trích xuất Deep Embedding đa phương thức (Image & Text) bằng CLIP (tùy chọn).

Module này tuyệt đối KHÔNG import `torch` hoặc `open_clip` ở đầu file để đảm bảo
import an toàn trên môi trường CI/CD hoặc máy không cài thư viện Deep Learning.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
from typing import Any, Dict, Tuple

import cv2
import numpy as np

DEFAULT_CLIP_MODEL: str = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED: str = "laion2b_s34b_b79k"

_CLIP_INSTALL_HINT: str = (
    "Thiếu thư viện Deep Learning để chạy CLIP. "
    "Vui lòng cài đặt các gói tùy chọn bằng lệnh: pip install -r requirements-dl.txt"
)

_CACHE_LOCK = threading.Lock()
_CLIP_MODEL_CACHE: Dict[Tuple[str, str, str], Tuple[Any, Any, Any, str]] = {}


def is_clip_available() -> bool:
    """Trả về True nếu môi trường đã cài đủ thư viện chạy CLIP, False nếu thiếu."""
    try:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("open_clip") is not None
            and importlib.util.find_spec("PIL") is not None
        )
    except Exception:
        return False


def clear_clip_cache() -> None:
    """Xóa bộ nhớ đệm mô hình CLIP (hữu ích khi giải phóng RAM hoặc kiểm thử)."""
    with _CACHE_LOCK:
        _CLIP_MODEL_CACHE.clear()


def _import_dl_dependencies() -> Tuple[Any, Any, Any]:
    """Lazy import các thư viện Deep Learning; ném RuntimeError nếu chưa cài đặt."""
    try:
        torch = importlib.import_module("torch")
        open_clip = importlib.import_module("open_clip")
        pil_image = importlib.import_module("PIL.Image")
    except Exception as exc:
        raise RuntimeError(_CLIP_INSTALL_HINT) from exc

    if torch is None or open_clip is None or pil_image is None:
        raise RuntimeError(_CLIP_INSTALL_HINT)
    return torch, open_clip, pil_image


def _load_clip_components(
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
) -> Tuple[Any, Any, Any, str, Any, Any]:
    """Nạp và cache mô hình CLIP, preprocess transform và tokenizer."""
    torch, open_clip, pil_image = _import_dl_dependencies()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = (model_name, pretrained, device)

    with _CACHE_LOCK:
        cached = _CLIP_MODEL_CACHE.get(cache_key)
        if cached is not None:
            model, preprocess, tokenizer, cached_device = cached
            return model, preprocess, tokenizer, cached_device, torch, pil_image

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(model_name)
        _CLIP_MODEL_CACHE[cache_key] = (model, preprocess, tokenizer, device)
        return model, preprocess, tokenizer, device, torch, pil_image


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vector 1D theo chuẩn L2 và ép kiểu float32."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Vector CLIP thu được rỗng hoặc chứa giá trị không hữu hạn.")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Chuẩn L2 của vector CLIP không hợp lệ.")
    return (arr / norm).astype(np.float32)


def extract_clip_image_embedding(img_bgr: np.ndarray) -> np.ndarray:
    """Trích xuất vector đặc trưng ảnh CLIP 1D float32 đã chuẩn hóa L2."""
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.shape[0] < 1
        or img_bgr.shape[1] < 1
    ):
        raise ValueError("Ảnh đầu vào cho CLIP phải là np.ndarray có shape (H, W, 3) hợp lệ.")
    if not np.issubdtype(img_bgr.dtype, np.number) or not np.all(np.isfinite(img_bgr)):
        raise ValueError("Ảnh đầu vào cho CLIP chứa giá trị không hợp lệ.")

    model, preprocess, _, device, torch, pil_image = _load_clip_components()

    if img_bgr.dtype == np.uint8:
        img_u8 = img_bgr
    else:
        scale = 255.0 if float(np.max(img_bgr)) <= 1.0 else 1.0
        img_u8 = np.clip(img_bgr * scale, 0, 255).astype(np.uint8)

    img_rgb = cv2.cvtColor(img_u8, cv2.COLOR_BGR2RGB)
    pil_img = pil_image.fromarray(img_rgb)
    image_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.encode_image(image_tensor)
    vec = features.squeeze(0).detach().cpu().numpy()
    return _l2_normalize_1d(vec)


def extract_clip_text_embedding(text: str) -> np.ndarray:
    """Trích xuất vector đặc trưng văn bản CLIP 1D float32 đã chuẩn hóa L2."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Chuỗi văn bản truy vấn CLIP không được rỗng.")

    model, _, tokenizer, device, torch, _ = _load_clip_components()
    tokens = tokenizer([text.strip()]).to(device)

    with torch.no_grad():
        features = model.encode_text(tokens)
    vec = features.squeeze(0).detach().cpu().numpy()
    return _l2_normalize_1d(vec)
