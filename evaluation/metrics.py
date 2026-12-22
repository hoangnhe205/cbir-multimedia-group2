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
    """Tính Độ chính xác tại Top-K — Precision@K (Slide 5, trang 26–28: |P ∩ R| / |R|).

    Args:
        retrieved_labels: Danh sách nhãn của các ảnh trả về theo thứ tự xếp hạng.
        query_label: Nhãn ground-truth của ảnh truy vấn.
        k: Số lượng kết quả Top-K cần đánh giá (k > 0).

    Returns:
        Giá trị Precision@K trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu `k <= 0`, `query_label` rỗng hoặc `retrieved_labels` rỗng.
    """
    if k <= 0 or not query_label or not str(query_label).strip():
        raise EvaluationDataError("Tham số k phải > 0 và nhãn truy vấn không được rỗng.")
    if not retrieved_labels:
        raise EvaluationDataError("Danh sách nhãn kết quả trả về không được rỗng.")

    # Đếm số ảnh đúng nhãn trong Top-K (|P ∩ R|), rồi chia cho K (|R|)
    top_k = retrieved_labels[:k]
    relevant_count = sum(1 for label in top_k if label == query_label)
    return float(relevant_count / k)


def recall_at_k(
    retrieved_labels: List[str],
    query_label: str,
    total_relevant: int,
    k: int,
) -> float:
    """Tính Độ trung thực tại Top-K — Recall@K (Slide 5, trang 26–28: |P ∩ R| / |P|).

    Args:
        retrieved_labels: Danh sách nhãn của các ảnh trả về theo thứ tự xếp hạng.
        query_label: Nhãn ground-truth của ảnh truy vấn.
        total_relevant: Tổng số ảnh cùng nhãn `query_label` có trong toàn bộ kho dữ liệu.
        k: Số lượng kết quả Top-K cần đánh giá (k > 0).

    Returns:
        Giá trị Recall@K trong đoạn `[0.0, 1.0]`.

    Raises:
        EvaluationDataError: Nếu `k <= 0`, `total_relevant <= 0`, `query_label` rỗng
            hoặc `retrieved_labels` rỗng.
    """
    if k <= 0 or total_relevant <= 0 or not query_label or not str(query_label).strip():
        raise EvaluationDataError(
            "Tham số k, total_relevant phải > 0 và nhãn truy vấn không được rỗng."
        )
    if not retrieved_labels:
        raise EvaluationDataError("Danh sách nhãn kết quả trả về không được rỗng.")

    # Đếm số ảnh đúng nhãn trong Top-K (|P ∩ R|), rồi chia cho tổng ảnh đúng trong kho (|P|)
    top_k = retrieved_labels[:k]
    relevant_count = sum(1 for label in top_k if label == query_label)
    return float(min(1.0, relevant_count / total_relevant))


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
        EvaluationDataError: Nếu `query_label` rỗng hoặc `retrieved_labels` rỗng.
    """
    if not query_label or not str(query_label).strip():
        raise EvaluationDataError("Nhãn truy vấn không được rỗng khi tính AP.")
    if not retrieved_labels:
        raise EvaluationDataError("Danh sách nhãn kết quả trả về không được rỗng khi tính AP.")

    relevant_hits = 0
    precision_sum = 0.0
    for rank, label in enumerate(retrieved_labels, start=1):
        if label == query_label:
            relevant_hits += 1
            precision_sum += relevant_hits / rank

    if relevant_hits == 0:
        return 0.0
    return float(precision_sum / relevant_hits)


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
    if (
        not query_labels
        or not all_retrieved_labels
        or len(all_retrieved_labels) != len(query_labels)
    ):
        raise EvaluationDataError(
            "Danh sách nhãn truy vấn rỗng hoặc số lượng không khớp với danh sách kết quả."
        )

    ap_scores = [
        average_precision(retrieved, q_label)
        for retrieved, q_label in zip(all_retrieved_labels, query_labels)
    ]
    return float(sum(ap_scores) / len(ap_scores))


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
    if not rounds_metrics:
        raise EvaluationDataError("Chưa có dữ liệu chỉ số các vòng để vẽ biểu đồ.")

    rounds = sorted(rounds_metrics.keys())
    x_positions = list(range(len(rounds)))
    round_labels = [f"Vòng {r}" for r in rounds]
    precisions = [float(rounds_metrics[r].get("precision", 0.0)) for r in rounds]
    recalls = [float(rounds_metrics[r].get("recall", 0.0)) for r in rounds]
    maps = [float(rounds_metrics[r].get("map", 0.0)) for r in rounds]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = [
        ("Precision@K", precisions, "o", "#1f77b4", (0, 8)),
        ("Recall@K", recalls, "s", "#ff7f0e", (0, -14)),
        ("mAP", maps, "^", "#2ca02c", (0, 8)),
    ]

    for label, values, marker, color, offset in series:
        ax.plot(
            x_positions,
            values,
            marker=marker,
            linewidth=2.0,
            markersize=7,
            color=color,
            label=label,
        )
        for x, y in zip(x_positions, values):
            ax.annotate(
                f"{y:.2f}",
                (x, y),
                textcoords="offset points",
                xytext=offset,
                ha="center",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(round_labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("Vòng phản hồi tương tác (Rocchio)")
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title("Hiệu năng truy vấn qua các vòng Relevance Feedback (Rocchio)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    return fig
