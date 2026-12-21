"""Module phản hồi tương tác người dùng (Relevance Feedback) bằng thuật toán Rocchio.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feature/feedback-eval`.
"""

from __future__ import annotations

from typing import List

import numpy as np

from core.errors import InvalidFeedbackError


def rocchio_update(
    query_vector: np.ndarray,
    relevant_vectors: List[np.ndarray],
    irrelevant_vectors: List[np.ndarray],
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.15,
) -> np.ndarray:
    """Cập nhật vector truy vấn theo công thức Rocchio (BR05: alpha=1.0, beta=0.75, gamma=0.15).

    Công thức mục tiêu:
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
        InvalidFeedbackError: Nếu cả `relevant_vectors` và `irrelevant_vectors` đều rỗng.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) cài đặt đầy đủ công thức Rocchio,
    # xử lý trường hợp D_r rỗng hoặc D_nr rỗng, cắt âm nếu cần và chuẩn hóa L2 vector đầu ra.
    if not relevant_vectors and not irrelevant_vectors:
        raise InvalidFeedbackError(
            "Vui lòng chọn ít nhất một ảnh Relevant hoặc Irrelevant trước khi cập nhật Rocchio."
        )

    q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    # Mock: dịch chuyển nhẹ vector giả lập để mô phỏng sự thay đổi giữa các vòng phản hồi
    shift = np.float32(0.01 * (len(relevant_vectors) - len(irrelevant_vectors) + 1))
    mock_updated = np.roll(q_vec, 1) + shift
    norm = float(np.linalg.norm(mock_updated))
    return (mock_updated / norm).astype(np.float32) if norm > 0.0 else q_vec
