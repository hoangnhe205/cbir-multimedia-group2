"""Module phát hiện và lọc ảnh trùng lặp/gần trùng bằng dHash và pHash.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feat/v2-foreground-dedup`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def _validate_bgr_image(img_bgr: np.ndarray) -> np.ndarray:
    """Kiểm tra ảnh BGR đầu vào hợp lệ và chuyển về uint8."""
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.shape[0] == 0
        or img_bgr.shape[1] == 0
    ):
        raise ValueError("Ảnh đầu vào phải là mảng NumPy BGR (H, W, 3) khác rỗng.")
    return img_bgr if img_bgr.dtype == np.uint8 else img_bgr.astype(np.uint8)


def _bits_to_int(bits: np.ndarray) -> int:
    """Chuyển mảng boolean 1D thành số nguyên không dấu."""
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Tính Difference Hash (dHash) 64-bit dạng số nguyên từ ảnh BGR."""
    if hash_size <= 0:
        raise ValueError("hash_size phải lớn hơn 0.")
    img_u8 = _validate_bgr_image(img_bgr)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return _bits_to_int(diff)


def compute_phash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Tính Perceptual Hash (pHash) 64-bit dạng số nguyên từ ảnh BGR."""
    if hash_size <= 0:
        raise ValueError("hash_size phải lớn hơn 0.")
    img_u8 = _validate_bgr_image(img_bgr)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:hash_size, :hash_size]
    ac_coeffs = low_freq.flatten()[1:]
    median_val = float(np.median(ac_coeffs)) if ac_coeffs.size > 0 else float(low_freq[0, 0])
    bits = low_freq > median_val
    return _bits_to_int(bits)


def hamming_distance(hash1: int, hash2: int) -> int:
    """Tính khoảng cách Hamming (số bit khác nhau) giữa hai mã hash."""
    return (int(hash1) ^ int(hash2)).bit_count()


def _compute_hash(img_bgr: np.ndarray, method: str = "dhash") -> int:
    if method == "dhash":
        return compute_dhash(img_bgr)
    if method == "phash":
        return compute_phash(img_bgr)
    raise ValueError(f"Phương pháp hash '{method}' không hợp lệ. Chỉ hỗ trợ 'dhash' hoặc 'phash'.")


def is_duplicate(
    img1_bgr: np.ndarray,
    img2_bgr: np.ndarray,
    threshold: int = 5,
    method: str = "dhash",
) -> bool:
    """Kiểm tra hai ảnh có trùng lặp hoặc gần trùng dựa trên ngưỡng Hamming."""
    h1 = _compute_hash(img1_bgr, method=method)
    h2 = _compute_hash(img2_bgr, method=method)
    return hamming_distance(h1, h2) <= threshold


def find_duplicates(
    image_paths: List[str],
    threshold: int = 5,
    method: str = "dhash",
) -> List[Dict[str, object]]:
    """Tìm các cặp ảnh trùng/gần trùng trong danh sách đường dẫn ảnh.

    Bỏ qua an toàn các file lỗi hoặc không đọc được, trả về danh sách dict
    sắp xếp tăng dần theo `distance`.
    """
    if method not in {"dhash", "phash"}:
        raise ValueError(f"Phương pháp hash '{method}' không hợp lệ. Chỉ hỗ trợ 'dhash' hoặc 'phash'.")

    hashes: List[tuple[str, int]] = []
    for raw_path in image_paths:
        path_str = str(raw_path)
        if not Path(path_str).is_file():
            continue
        img = cv2.imread(path_str)
        if img is None:
            continue
        try:
            img_hash = _compute_hash(img, method=method)
        except ValueError:
            continue
        hashes.append((path_str, img_hash))

    duplicates: List[Dict[str, object]] = []
    for i in range(len(hashes)):
        path_a, hash_a = hashes[i]
        for j in range(i + 1, len(hashes)):
            path_b, hash_b = hashes[j]
            dist = hamming_distance(hash_a, hash_b)
            if dist <= threshold:
                duplicates.append(
                    {
                        "path_a": path_a,
                        "path_b": path_b,
                        "distance": dist,
                        "method": method,
                    }
                )

    duplicates.sort(key=lambda item: int(item["distance"]))
    return duplicates
