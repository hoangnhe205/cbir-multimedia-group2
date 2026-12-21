"""Module đánh giá hiệu năng hệ thống CBIR (Precision@K, Recall@K, AP, mAP) & trực quan hóa.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feature/feedback-eval`.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from core.errors import EvaluationDataError


def precision_at_k(
    retrieved_labels: List[str],
    query_label: str,
    k: int,
) -> float:
    """Tính độ chính xác tại Top-K (Precision@K).

    Args:
        retrieved_labels: Danh sách nhãn của các ảnh trả về theo thứ tự xếp hạng.
        query_label: Nhãn ground-truth của ảnh truy vấn.
        k: Số lượng kết quả Top-K cần đánh giá (k > 0).

    Returns:
        Giá trị Precision@K trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu `k <= 0` hoặc `query_label` rỗng.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) cài đặt công thức:
    # Precision@K = (số ảnh có label == query_label trong top K) / K.
    if k <= 0 or not query_label:
        raise EvaluationDataError("Tham số k phải > 0 và nhãn truy vấn không được rỗng.")
    return 0.65


def recall_at_k(
    retrieved_labels: List[str],
    query_label: str,
    total_relevant: int,
    k: int,
) -> float:
    """Tính độ bao phủ tại Top-K (Recall@K).

    Args:
        retrieved_labels: Danh sách nhãn của các ảnh trả về theo thứ tự xếp hạng.
        query_label: Nhãn ground-truth của ảnh truy vấn.
        total_relevant: Tổng số ảnh cùng nhãn `query_label` có trong toàn bộ kho dữ liệu.
        k: Số lượng kết quả Top-K cần đánh giá (k > 0).

    Returns:
        Giá trị Recall@K trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu `k <= 0`, `total_relevant <= 0`, hoặc `query_label` rỗng.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) cài đặt công thức:
    # Recall@K = (số ảnh đúng trong top K) / total_relevant.
    if k <= 0 or total_relevant <= 0 or not query_label:
        raise EvaluationDataError("Tham số k, total_relevant phải > 0 và nhãn truy vấn không rỗng.")
    return 0.50


def average_precision(
    retrieved_labels: List[str],
    query_label: str,
) -> float:
    """Tính Average Precision (AP) cho một truy vấn đơn lẻ.

    Args:
        retrieved_labels: Danh sách nhãn các ảnh trả về theo thứ tự xếp hạng.
        query_label: Nhãn ground-truth của ảnh truy vấn.

    Returns:
        Giá trị AP trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu `query_label` rỗng.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) cài đặt công thức Average Precision (AP).
    if not query_label:
        raise EvaluationDataError("Nhãn truy vấn không được rỗng khi tính AP.")
    return 0.70


def mean_average_precision(
    all_retrieved_labels: List[List[str]],
    query_labels: List[str],
) -> float:
    """Tính Mean Average Precision (mAP) trên toàn bộ tập truy vấn đánh giá.

    Args:
        all_retrieved_labels: Danh sách kết quả nhãn trả về cho từng truy vấn.
        query_labels: Danh sách nhãn ground-truth tương ứng với từng truy vấn.

    Returns:
        Giá trị mAP trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu danh sách rỗng hoặc độ dài hai danh sách không khớp.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) cài đặt tính trung bình AP trên tất cả truy vấn.
    if not query_labels or len(all_retrieved_labels) != len(query_labels):
        raise EvaluationDataError(
            "Danh sách nhãn truy vấn rỗng hoặc số lượng không khớp với danh sách kết quả."
        )
    return 0.72


def evaluate_feedback_rounds(
    rounds_metrics: Dict[int, Dict[str, float]],
) -> Figure:
    """Vẽ biểu đồ Matplotlib so sánh Precision@K, Recall@K và mAP qua các vòng phản hồi Rocchio.

    Args:
        rounds_metrics: Dictionary ánh xạ số vòng (`0, 1, 2, ...`) sang các chỉ số:
            VD: `{0: {"precision": 0.60, "recall": 0.45, "map": 0.62}, 1: {...}}`.

    Returns:
        Đối tượng `matplotlib.figure.Figure` sẵn sàng hiển thị trên Streamlit bằng `st.pyplot(fig)`.

    Raises:
        EvaluationDataError: Nếu `rounds_metrics` rỗng.
    """
    # TODO: Bùi Ngọc Tùng Sơn (2351160546) tùy chỉnh biểu đồ phân tích chi tiết
    # (thêm chú thích số liệu trên cột/điểm, so sánh cấu hình trọng số đặc trưng, xuất ảnh PNG báo cáo).
    if not rounds_metrics:
        raise EvaluationDataError("Chưa có dữ liệu chỉ số các vòng để vẽ biểu đồ.")

    rounds = sorted(rounds_metrics.keys())
    round_labels = [f"Vòng {r}" for r in rounds]
    precisions = [rounds_metrics[r].get("precision", 0.0) for r in rounds]
    recalls = [rounds_metrics[r].get("recall", 0.0) for r in rounds]
    maps = [rounds_metrics[r].get("map", 0.0) for r in rounds]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(round_labels, precisions, marker="o", label="Precision@K (Mock)")
    ax.plot(round_labels, recalls, marker="s", label="Recall@K (Mock)")
    ax.plot(round_labels, maps, marker="^", label="mAP (Mock)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Vòng phản hồi tương tác (Rocchio)")
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title("Hiệu năng truy vấn qua các vòng Relevance Feedback (Dữ liệu mô phỏng)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    return fig
