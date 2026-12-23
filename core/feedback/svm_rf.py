"""Module phản hồi tương tác nâng cao: Linear SVM Active Learning & Alpha-Query Expansion.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feat/v2-active-svm-tsne`.

Toàn bộ thuật toán được tự cài đặt trực tiếp bằng NumPy (không phụ thuộc scikit-learn):
1. `alpha_query_expansion`: tổng hợp truy vấn lũy thừa (αQE) giữ tốt cấu trúc đa cụm.
2. `LinearSVMFeedback`: SVM tuyến tính (L2-regularized Hinge Loss) + Active Learning
   uncertainty sampling chọn ảnh gần siêu phẳng phân tách nhất để hỏi người dùng.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.errors import InvalidFeedbackError
from core.feedback.rocchio import _l2_normalize_1d, _validate_vector_list


def alpha_query_expansion(
    query_vector: np.ndarray,
    relevant_vectors: List[np.ndarray],
    alpha: float = 3.0,
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Mở rộng truy vấn bằng Alpha-Query Expansion (αQE) có trọng số tương đồng.

    Công thức:
        q_new = norm_L2(q_old + sum(w_j * d_j))
    Trong đó mặc định `w_j = max(0, q_old · d_j)^alpha`, ưu tiên các ảnh phù hợp
    nằm gần truy vấn và giảm nhiễu từ các ảnh xa trong lớp đa cụm.

    Args:
        query_vector: Vector truy vấn hiện tại (1D `np.float32`, chuẩn hóa L2).
        relevant_vectors: Danh sách vector ảnh Relevant.
        alpha: Số mũ nhấn mạnh độ tương đồng (`alpha >= 0`, mặc định `3.0`).
        weights: Trọng số tùy chọn không âm cho từng vector Relevant.

    Returns:
        Vector truy vấn mới 1D `np.float32`, đã chuẩn hóa L2.

    Raises:
        InvalidFeedbackError: Nếu đầu vào rỗng, lệch số chiều, hoặc tham số không hợp lệ.
    """
    if not relevant_vectors:
        raise InvalidFeedbackError("Alpha-Query Expansion yêu cầu ít nhất một vector Relevant.")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise InvalidFeedbackError("Tham số alpha phải là số thực hữu hạn và không âm.")

    q_raw = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if q_raw.size == 0 or not np.all(np.isfinite(q_raw)):
        raise InvalidFeedbackError("Vector truy vấn rỗng hoặc chứa giá trị NaN/Inf.")

    dim = q_raw.shape[0]
    q_norm = _l2_normalize_1d(q_raw.astype(np.float64)).astype(np.float64)
    rel_list = _validate_vector_list(relevant_vectors, dim, "Relevant")

    if weights is not None:
        if len(weights) != len(rel_list):
            raise InvalidFeedbackError(
                f"Độ dài weights ({len(weights)}) không khớp với số vector Relevant ({len(rel_list)})."
            )
        w_vals = [float(w) for w in weights]
        if not all(np.isfinite(w) and w >= 0.0 for w in w_vals):
            raise InvalidFeedbackError("Các giá trị trong weights phải hữu hạn và không âm.")
    else:
        w_vals = []
        for vec in rel_list:
            vec_unit = _l2_normalize_1d(vec).astype(np.float64)
            sim = max(0.0, float(np.dot(q_norm, vec_unit)))
            w_vals.append(sim ** float(alpha))

    updated = q_norm.copy()
    for w, vec in zip(w_vals, rel_list):
        if w > 0.0:
            updated += w * _l2_normalize_1d(vec).astype(np.float64)

    normalized = _l2_normalize_1d(updated)
    if float(np.dot(normalized, normalized)) > 0.0:
        return normalized
    return _l2_normalize_1d(q_norm)


class LinearSVMFeedback:
    """Bộ phân loại Linear SVM tự cài đặt cho Relevance Feedback & Active Learning.

    Tối ưu hàm mất mát Hinge Loss chuẩn hóa L2:
        J(w, b) = 0.5 * ||w||^2 + C * sum(max(0, 1 - y_i * (w·x_i + b)))
    bằng thuật toán hạ gradient dưới (subgradient descent) với tốc độ học giảm dần.
    """

    def __init__(
        self,
        c_reg: float = 1.0,
        learning_rate: float = 0.1,
        epochs: int = 200,
        random_state: int = 42,
    ) -> None:
        if not np.isfinite(c_reg) or c_reg <= 0.0:
            raise InvalidFeedbackError("Tham số điều chuẩn c_reg (C) phải lớn hơn 0.")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise InvalidFeedbackError("learning_rate phải lớn hơn 0.")
        if epochs <= 0:
            raise InvalidFeedbackError("Số vòng lặp epochs phải là số nguyên dương.")

        self.c_reg = float(c_reg)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.random_state = int(random_state)
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.dimension: Optional[int] = None

    def fit(
        self,
        relevant_vectors: List[np.ndarray],
        irrelevant_vectors: List[np.ndarray],
        query_vector: Optional[np.ndarray] = None,
    ) -> "LinearSVMFeedback":
        """Huấn luyện siêu phẳng SVM phân tách nhóm Relevant (+1) và Irrelevant (-1).

        Nếu chỉ có một phía phản hồi (chỉ Relevant hoặc chỉ Irrelevant), bộ phân loại
        sẽ tự chuyển sang hướng vector tâm cụm chuẩn hóa L2 để vẫn xếp hạng mượt mà.
        """
        if not relevant_vectors and not irrelevant_vectors:
            raise InvalidFeedbackError(
                "Cần ít nhất một vector Relevant hoặc Irrelevant để huấn luyện SVM Feedback."
            )

        ref_vec = query_vector
        if ref_vec is None:
            ref_vec = relevant_vectors[0] if relevant_vectors else irrelevant_vectors[0]
        ref_arr = np.asarray(ref_vec, dtype=np.float32).reshape(-1)
        if ref_arr.size == 0 or not np.all(np.isfinite(ref_arr)):
            raise InvalidFeedbackError("Vector tham chiếu rỗng hoặc chứa NaN/Inf.")

        dim = ref_arr.shape[0]
        self.dimension = dim

        pos_list = _validate_vector_list(relevant_vectors, dim, "Relevant") if relevant_vectors else []
        neg_list = _validate_vector_list(irrelevant_vectors, dim, "Irrelevant") if irrelevant_vectors else []

        q_unit = (
            _l2_normalize_1d(ref_arr.astype(np.float64)).astype(np.float64)
            if query_vector is not None
            else np.zeros(dim, dtype=np.float64)
        )

        # Trường hợp thiếu 1 lớp: không thể dựng lề hai phía chuẩn -> suy biến về hướng có thông tin
        if not neg_list:
            pos_mean = np.mean(np.stack(pos_list, axis=0), axis=0)
            direction = q_unit + 0.75 * pos_mean if query_vector is not None else pos_mean
            self.weights = _l2_normalize_1d(direction).astype(np.float64)
            self.bias = 0.0
            return self

        if not pos_list and query_vector is not None:
            # Dùng chính query_vector làm mẫu dương duy nhất để dựng siêu phẳng với nhóm Irrelevant
            pos_list = [q_unit]
        elif not pos_list:
            neg_mean = np.mean(np.stack(neg_list, axis=0), axis=0)
            self.weights = _l2_normalize_1d(-neg_mean).astype(np.float64)
            self.bias = 0.0
            return self

        # Bước 1: Gom mẫu dương (+1: Relevant) và mẫu âm (-1: Irrelevant) đã chuẩn hóa L2
        x_samples: List[np.ndarray] = []
        y_samples: List[float] = []
        if query_vector is not None:
            x_samples.append(q_unit)
            y_samples.append(1.0)
        for vec in pos_list:
            x_samples.append(_l2_normalize_1d(vec).astype(np.float64))
            y_samples.append(1.0)
        for vec in neg_list:
            x_samples.append(_l2_normalize_1d(vec).astype(np.float64))
            y_samples.append(-1.0)

        x_mat = np.stack(x_samples, axis=0)  # (n, dim)
        y_vec = np.asarray(y_samples, dtype=np.float64)  # (n,)
        n_samples = x_mat.shape[0]

        # Bước 2: Khởi tạo pháp tuyến w hướng từ tâm cụm âm -> tâm cụm dương
        pos_center = np.mean(x_mat[y_vec > 0], axis=0)
        neg_center = np.mean(x_mat[y_vec < 0], axis=0)
        w = _l2_normalize_1d(pos_center - neg_center).astype(np.float64)
        b = 0.0

        # Bước 3: Lặp tối ưu Hinge Loss bằng hạ gradient dưới (subgradient descent)
        # - Nếu mẫu nằm sai phía hoặc sát ranh giới (y_i * (w·x_i + b) < 1): kéo w, b về phía đúng
        # - Nếu mẫu đã tách tốt (>= 1): chỉ co nhẹ w (điều chuẩn L2 để tăng lề an toàn)
        rng = np.random.default_rng(self.random_state)
        for epoch in range(1, self.epochs + 1):
            lr = self.learning_rate / (1.0 + 0.02 * epoch)
            indices = rng.permutation(n_samples)
            for idx in indices:
                xi = x_mat[idx]
                yi = y_vec[idx]
                margin = yi * (float(np.dot(w, xi)) + b)
                if margin < 1.0:
                    w = (1.0 - lr) * w + lr * self.c_reg * yi * xi
                    b = b + lr * self.c_reg * yi
                else:
                    w = (1.0 - lr) * w

        self.weights = w
        self.bias = float(b)
        return self

    def get_query_vector(self) -> np.ndarray:
        """Trả về vector pháp tuyến `w` đã chuẩn hóa L2 (`float32`) dùng trực tiếp cho FAISS."""
        if self.weights is None:
            raise InvalidFeedbackError("Mô hình SVM chưa được huấn luyện (gọi fit() trước).")
        return _l2_normalize_1d(self.weights)

    def decision_function(self, candidate_vectors: np.ndarray | List[np.ndarray]) -> np.ndarray:
        """Tính giá trị hàm quyết định f(x) = w·x + b cho từng vector ứng viên."""
        if self.weights is None or self.dimension is None:
            raise InvalidFeedbackError("Mô hình SVM chưa được huấn luyện (gọi fit() trước).")

        mat = np.asarray(candidate_vectors, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        if mat.ndim != 2 or mat.shape[1] != self.dimension:
            raise InvalidFeedbackError(
                f"Kỳ vọng ma trận ứng viên (M, {self.dimension}), nhận được {mat.shape}."
            )
        if not np.all(np.isfinite(mat)):
            raise InvalidFeedbackError("Ma trận ứng viên chứa giá trị NaN/Inf.")
        return mat @ self.weights + self.bias

    def rank_candidates(
        self,
        candidate_vectors: np.ndarray | List[np.ndarray],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Xếp hạng ứng viên giảm dần theo điểm quyết định SVM."""
        if top_k <= 0:
            raise InvalidFeedbackError("Tham số top_k phải lớn hơn 0.")
        scores = self.decision_function(candidate_vectors)
        order = np.argsort(-scores)[: min(int(top_k), scores.shape[0])]
        return [(int(i), float(scores[i])) for i in order]

    def select_active_samples(
        self,
        candidate_vectors: np.ndarray | List[np.ndarray],
        n_samples: int = 5,
        exclude_indices: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Chọn mẫu bất định nhất (Uncertainty Sampling) để hỏi người dùng vòng kế tiếp.

        Các ảnh có `|w·x + b|` nhỏ nhất nằm gần siêu phẳng phân tách nhất — việc gán
        nhãn các ảnh này mang lại lượng thông tin lớn nhất cho bộ phân loại.
        """
        if n_samples <= 0:
            raise InvalidFeedbackError("Tham số n_samples phải lớn hơn 0.")
        scores = self.decision_function(candidate_vectors)
        abs_margins = np.abs(scores)

        excluded = set(int(i) for i in (exclude_indices or []))
        eligible = [i for i in range(scores.shape[0]) if i not in excluded]
        eligible.sort(key=lambda i: float(abs_margins[i]))
        return eligible[: min(int(n_samples), len(eligible))]


def svm_active_feedback_update(
    query_vector: np.ndarray,
    relevant_vectors: List[np.ndarray],
    irrelevant_vectors: List[np.ndarray],
    candidate_vectors: Optional[np.ndarray | List[np.ndarray]] = None,
    top_k: int = 10,
    n_active_samples: int = 5,
    c_reg: float = 1.0,
    learning_rate: float = 0.1,
    epochs: int = 200,
) -> Dict[str, Any]:
    """API tiện lợi chạy một vòng SVM Active Learning hoàn chỉnh."""
    model = LinearSVMFeedback(c_reg=c_reg, learning_rate=learning_rate, epochs=epochs)
    model.fit(relevant_vectors, irrelevant_vectors, query_vector=query_vector)
    result: Dict[str, Any] = {
        "query_vector": model.get_query_vector(),
        "bias": model.bias,
        "scores": None,
        "ranking": [],
        "active_query_indices": [],
    }
    if candidate_vectors is not None and len(candidate_vectors) > 0:
        scores = model.decision_function(candidate_vectors)
        result["scores"] = scores.astype(np.float32)
        result["ranking"] = model.rank_candidates(candidate_vectors, top_k=top_k)
        result["active_query_indices"] = model.select_active_samples(
            candidate_vectors, n_samples=n_active_samples
        )
    return result
