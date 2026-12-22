"""Module phản hồi tương tác người dùng (Relevance Feedback) bằng thuật toán Rocchio.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feature/feedback-eval`.
Cài đặt trực tiếp công thức Rocchio và chuẩn hóa L2 (không gọi hàm thư viện bậc cao).
"""

from __future__ import annotations

from typing import List

import numpy as np

from core.errors import InvalidFeedbackError


def _validate_vector_list(
    vectors: List[np.ndarray],
    expected_dim: int,
    group_name: str,
) -> List[np.ndarray]:
    """Chuẩn hóa danh sách vector phản hồi về mảng 1D `float64` và kiểm tra tính hợp lệ."""
    validated: List[np.ndarray] = []
    for idx, vec in enumerate(vectors):
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != expected_dim:
            raise InvalidFeedbackError(
                f"Vector {group_name} thứ {idx} có số chiều ({arr.shape[0]}) "
                f"không khớp với vector truy vấn ({expected_dim})."
            )
        if not np.all(np.isfinite(arr)):
            raise InvalidFeedbackError(
                f"Vector {group_name} thứ {idx} chứa giá trị không hợp lệ (NaN/Inf)."
            )
        validated.append(arr.astype(np.float64))
    return validated


def _compute_centroid(vectors: List[np.ndarray], dim: int) -> np.ndarray:
    """Tự tính vector tâm cụm (centroid) = (1 / |D|) * sum(d_i for d_i in D)."""
    acc = np.zeros(dim, dtype=np.float64)
    for vec in vectors:
        acc += vec
    return acc / float(len(vectors))


def _l2_normalize_1d(vector: np.ndarray) -> np.ndarray:
    """Tự chuẩn hóa L2: v / sqrt(sum(v_i^2)) về kiểu `float32`."""
    norm_sq = float(np.dot(vector, vector))
    if norm_sq > 0.0 and np.isfinite(norm_sq):
        return (vector / np.sqrt(norm_sq)).astype(np.float32)
    return np.zeros(vector.shape, dtype=np.float32)


def rocchio_update(
    query_vector: np.ndarray,
    relevant_vectors: List[np.ndarray],
    irrelevant_vectors: List[np.ndarray],
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.15,
) -> np.ndarray:
    """Cập nhật vector truy vấn theo công thức Rocchio (BR05: alpha=1.0, beta=0.75, gamma=0.15).

    Công thức:
        q_new = alpha * q_old
                + (beta / |D_r|) * sum(d_j for d_j in D_r)
                - (gamma / |D_nr|) * sum(d_k for d_k in D_nr)
    Sau đó chuẩn hóa L2 để dùng tiếp cho tìm kiếm Cosine Similarity trên FAISS.

    Args:
        query_vector: Vector truy vấn hiện tại (1D `np.float32`, đã chuẩn hóa L2).
        relevant_vectors: Danh sách vector các ảnh người dùng đánh dấu Phù hợp (Relevant).
        irrelevant_vectors: Danh sách vector các ảnh người dùng đánh dấu Không phù hợp (Irrelevant).
        alpha: Hệ số giữ lại truy vấn gốc (mặc định 1.0).
        beta: Hệ số kéo về phía các ảnh phù hợp (mặc định 0.75).
        gamma: Hệ số đẩy ra xa các ảnh không phù hợp (mặc định 0.15).

    Returns:
        Vector truy vấn mới `q_new` (1D `np.ndarray`, dtype `np.float32`), đã chuẩn hóa L2.

    Raises:
        InvalidFeedbackError: Nếu cả `relevant_vectors` và `irrelevant_vectors` đều rỗng,
            tham số không hợp lệ, hoặc số chiều vector không khớp.
    """
    if not relevant_vectors and not irrelevant_vectors:
        raise InvalidFeedbackError(
            "Vui lòng chọn ít nhất một ảnh Relevant hoặc Irrelevant trước khi cập nhật Rocchio."
        )

    if (
        not np.isfinite(alpha)
        or not np.isfinite(beta)
        or not np.isfinite(gamma)
        or alpha < 0.0
        or beta < 0.0
        or gamma < 0.0
    ):
        raise InvalidFeedbackError(
            "Tham số Rocchio (alpha, beta, gamma) phải là số thực hữu hạn và không âm."
        )

    q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if q_vec.size == 0 or not np.all(np.isfinite(q_vec)):
        raise InvalidFeedbackError(
            "Vector truy vấn ban đầu rỗng hoặc chứa giá trị không hợp lệ (NaN/Inf)."
        )

    dim = q_vec.shape[0]
    updated = float(alpha) * q_vec.astype(np.float64)

    if relevant_vectors:
        rel_list = _validate_vector_list(relevant_vectors, dim, "Relevant")
        updated = updated + float(beta) * _compute_centroid(rel_list, dim)

    if irrelevant_vectors:
        irrel_list = _validate_vector_list(irrelevant_vectors, dim, "Irrelevant")
        updated = updated - float(gamma) * _compute_centroid(irrel_list, dim)

    normalized = _l2_normalize_1d(updated)
    if float(np.dot(normalized, normalized)) > 0.0:
        return normalized

    return _l2_normalize_1d(q_vec.astype(np.float64))
