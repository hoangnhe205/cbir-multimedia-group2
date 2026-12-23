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
    initial_query_vector: np.ndarray | None = None,
    pi: float = 0.0,
) -> np.ndarray:
    """Cập nhật vector truy vấn theo thuật toán phản hồi thích hợp Rocchio (BR05).

    Công thức chuẩn Rocchio (và tương thích công thức tổng quát Slide 5, trang 25):
        q_new = pi * q_0
                + alpha * q_old
                + (beta / |D_r|) * sum(d_j for d_j in D_r)
                - (gamma / |D_nr|) * sum(d_k for d_k in D_nr)

    Ghi chú đối chiếu Slide 5 (trang 25):
        Slide viết: Q_{i+1} = π·Q_0 + ω·Q_i + α·∑_{d∈R} D_d + β·∑_{d∈I} D_d (β ≤ 0).
        Ở đây mặc định pi=0.0 (giữ đúng chữ ký v1.0), dấu trừ đứng trước gamma ≥ 0,
        và chia cho |D_r|, |D_nr| để lấy tâm cụm (tránh lệch khi số ảnh chọn không đều).

    Args:
        query_vector: Vector truy vấn hiện tại `Q_i` (1D `np.float32`, chuẩn hóa L2).
        relevant_vectors: Danh sách vector ảnh Phù hợp (`D_r`).
        irrelevant_vectors: Danh sách vector ảnh Không phù hợp (`D_nr`).
        alpha: Hệ số giữ lại truy vấn hiện tại (tương ứng `ω`, mặc định 1.0).
        beta: Hệ số kéo về tâm cụm ảnh Phù hợp (mặc định 0.75).
        gamma: Hệ số đẩy xa tâm cụm ảnh Không phù hợp (mặc định 0.15).
        initial_query_vector: Vector truy vấn ban đầu `Q_0` (tùy chọn theo Slide 5).
        pi: Hệ số neo vào truy vấn gốc `Q_0` (mặc định 0.0 để tương thích v1.0).

    Returns:
        Vector truy vấn mới `q_new` (1D `np.float32`), đã chuẩn hóa L2.

    Raises:
        InvalidFeedbackError: Nếu phản hồi rỗng, tham số sai, hoặc lệch số chiều vector.
    """
    # Bước 1: Kiểm tra quy tắc BR04 — bắt buộc chọn ít nhất 1 ảnh Relevant hoặc Irrelevant
    if not relevant_vectors and not irrelevant_vectors:
        raise InvalidFeedbackError(
            "Vui lòng chọn ít nhất một ảnh Relevant hoặc Irrelevant trước khi cập nhật Rocchio."
        )

    # Bước 2: Kiểm tra các trọng số không âm và hữu hạn
    if (
        not np.isfinite(alpha)
        or not np.isfinite(beta)
        or not np.isfinite(gamma)
        or not np.isfinite(pi)
        or alpha < 0.0
        or beta < 0.0
        or gamma < 0.0
        or pi < 0.0
    ):
        raise InvalidFeedbackError(
            "Tham số Rocchio (alpha, beta, gamma, pi) phải là số thực hữu hạn và không âm."
        )

    # Bước 3: Kiểm tra vector truy vấn hiện tại Q_i
    q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if q_vec.size == 0 or not np.all(np.isfinite(q_vec)):
        raise InvalidFeedbackError(
            "Vector truy vấn ban đầu rỗng hoặc chứa giá trị không hợp lệ (NaN/Inf)."
        )

    dim = q_vec.shape[0]

    # Bước 4: Khởi tạo vector mới = α * Q_i (+ π * Q_0 nếu có truyền truy vấn gốc)
    updated = float(alpha) * q_vec.astype(np.float64)
    if initial_query_vector is not None and pi > 0.0:
        q0_vec = np.asarray(initial_query_vector, dtype=np.float32).reshape(-1)
        if q0_vec.shape[0] != dim or not np.all(np.isfinite(q0_vec)):
            raise InvalidFeedbackError(
                f"Vector truy vấn gốc Q_0 phải có đúng {dim} chiều và không chứa NaN/Inf."
            )
        updated = updated + float(pi) * q0_vec.astype(np.float64)

    # Bước 5: Kéo về tâm cụm ảnh Phù hợp (Relevant): + β * trung bình(D_r)
    if relevant_vectors:
        rel_list = _validate_vector_list(relevant_vectors, dim, "Relevant")
        updated = updated + float(beta) * _compute_centroid(rel_list, dim)

    # Bước 6: Đẩy xa tâm cụm ảnh Không phù hợp (Irrelevant): - γ * trung bình(D_nr)
    if irrelevant_vectors:
        irrel_list = _validate_vector_list(irrelevant_vectors, dim, "Irrelevant")
        updated = updated - float(gamma) * _compute_centroid(irrel_list, dim)

    # Bước 7: Chuẩn hóa L2 để tích vô hướng trên FAISS đúng bằng Cosine Similarity
    normalized = _l2_normalize_1d(updated)
    if float(np.dot(normalized, normalized)) > 0.0:
        return normalized

    return _l2_normalize_1d(q_vec.astype(np.float64))


def pseudo_relevance_feedback(
    query_vector: np.ndarray,
    candidate_vectors: List[np.ndarray],
    top_k: int = 5,
    alpha: float = 1.0,
    beta: float = 0.75,
    scores: List[float] | None = None,
) -> np.ndarray:
    """Cập nhật truy vấn tự động bằng Pseudo-Relevance Feedback (PRF).

    Giả định `top_k` ảnh xếp hạng cao nhất từ vòng tìm kiếm đầu tiên đều là
    Relevant (D_r) và gọi lại `rocchio_update()` với `irrelevant_vectors=[]`
    mà không cần người dùng tích chọn thủ công.

    Args:
        query_vector: Vector truy vấn hiện tại (1D `np.float32`, đã chuẩn hóa L2).
        candidate_vectors: Danh sách vector ảnh kết quả từ vòng tìm kiếm đầu tiên.
        top_k: Số lượng ảnh đứng đầu tự động chọn làm Relevant (phải > 0).
        alpha: Hệ số giữ lại truy vấn gốc (mặc định 1.0).
        beta: Hệ số kéo về phía tâm cụm Top-K (mặc định 0.75).
        scores: Điểm tương đồng tùy chọn đi kèm từng candidate. Nếu cung cấp,
            hàm sẽ sắp xếp giảm dần theo `scores` trước khi lấy `top_k`.

    Returns:
        Vector truy vấn mới `q_prf` (1D `np.ndarray`, dtype `np.float32`), đã chuẩn hóa L2.

    Raises:
        InvalidFeedbackError: Nếu `top_k <= 0`, `candidate_vectors` rỗng,
            hoặc `scores` không hợp lệ / không khớp độ dài.
    """
    if (
        not isinstance(top_k, (int, np.integer))
        or isinstance(top_k, (bool, np.bool_))
        or int(top_k) <= 0
    ):
        raise InvalidFeedbackError("Tham số top_k cho PRF phải là số nguyên dương.")
    if not candidate_vectors:
        raise InvalidFeedbackError(
            "Danh sách candidate_vectors rỗng, không thể thực hiện Pseudo-Relevance Feedback."
        )

    ordered_candidates = list(candidate_vectors)
    if scores is not None:
        if len(scores) != len(candidate_vectors):
            raise InvalidFeedbackError(
                f"Độ dài scores ({len(scores)}) không khớp với số lượng candidate_vectors ({len(candidate_vectors)})."
            )
        numeric_scores = [float(s) for s in scores]
        if not all(np.isfinite(s) for s in numeric_scores):
            raise InvalidFeedbackError("Danh sách scores chứa giá trị không hợp lệ (NaN/Inf).")
        order = sorted(range(len(ordered_candidates)), key=lambda i: numeric_scores[i], reverse=True)
        ordered_candidates = [ordered_candidates[i] for i in order]

    pseudo_relevant = ordered_candidates[: min(int(top_k), len(ordered_candidates))]
    return rocchio_update(
        query_vector=query_vector,
        relevant_vectors=pseudo_relevant,
        irrelevant_vectors=[],
        alpha=alpha,
        beta=beta,
        gamma=0.0,
    )
