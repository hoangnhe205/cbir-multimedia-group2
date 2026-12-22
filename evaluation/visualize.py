"""Module trực quan hóa đánh giá chuyên sâu cho hệ thống CBIR.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feat/v2-active-svm-tsne`.

Bao gồm (tự cài đặt bằng NumPy + Matplotlib, không cần scikit-learn / umap-learn):
- PR-Curve (Precision-Recall Curve nội suy 11 điểm / tùy chọn).
- Confusion Matrix Top-K theo nhãn lớp.
- PCA 2D & t-SNE 2D vẽ các cụm ảnh trong không gian vector đặc trưng.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from core.errors import EvaluationDataError
from evaluation.metrics import average_precision


def compute_precision_recall_curve(
    all_retrieved_labels: List[List[str]],
    query_labels: List[str],
    num_points: int = 11,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Tính đường cong Precision-Recall nội suy trung bình (macro-averaged) trên tập truy vấn.

    Args:
        all_retrieved_labels: Danh sách kết quả nhãn xếp hạng cho từng truy vấn.
        query_labels: Nhãn ground-truth tương ứng với từng truy vấn.
        num_points: Số mốc recall chuẩn (mặc định 11 điểm: 0.0, 0.1, ..., 1.0).

    Returns:
        Tuple `(recall_grid, mean_precision, mean_ap)`.
    """
    if (
        not query_labels
        or not all_retrieved_labels
        or len(all_retrieved_labels) != len(query_labels)
    ):
        raise EvaluationDataError("Dữ liệu tính PR-Curve rỗng hoặc không khớp độ dài.")
    if num_points < 2:
        raise EvaluationDataError("Tham số num_points cho PR-Curve phải >= 2.")

    recall_grid = np.linspace(0.0, 1.0, num_points)
    interp_precisions: List[np.ndarray] = []
    ap_values: List[float] = []

    for retrieved, q_label in zip(all_retrieved_labels, query_labels):
        if not q_label or not retrieved:
            raise EvaluationDataError("Nhãn truy vấn hoặc danh sách kết quả không được rỗng.")
        hits = np.array([1.0 if lbl == q_label else 0.0 for lbl in retrieved], dtype=np.float64)
        total_pos = float(np.sum(hits))
        if total_pos <= 0.0:
            interp_precisions.append(np.zeros(num_points, dtype=np.float64))
            ap_values.append(0.0)
            continue

        cum_hits = np.cumsum(hits)
        ranks = np.arange(1, len(retrieved) + 1, dtype=np.float64)
        precisions = cum_hits / ranks
        recalls = cum_hits / total_pos

        # Nội suy bao trên (monotonic envelope): p_interp(r) = max_{r' >= r} p(r')
        curve = np.array(
            [
                float(np.max(precisions[recalls >= r_thr])) if np.any(recalls >= r_thr) else 0.0
                for r_thr in recall_grid
            ],
            dtype=np.float64,
        )
        interp_precisions.append(curve)
        ap_values.append(average_precision(retrieved, q_label))

    mean_precision = np.mean(np.stack(interp_precisions, axis=0), axis=0)
    mean_ap = float(np.mean(ap_values))
    return recall_grid, mean_precision, mean_ap


def plot_precision_recall_curve(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    title: str = "Biểu đồ đường cong Precision-Recall (PR-Curve)",
) -> Figure:
    """Vẽ một hoặc nhiều đường cong PR-Curve để so sánh các phương pháp trích xuất/phản hồi."""
    if not curves:
        raise EvaluationDataError("Chưa có dữ liệu đường cong PR-Curve để vẽ.")

    fig, ax = plt.subplots(figsize=(8, 5))
    for method_name, (recalls, precisions, map_val) in curves.items():
        ax.plot(
            recalls,
            precisions,
            marker="o",
            markersize=4.5,
            linewidth=2.0,
            label=f"{method_name} (mAP = {map_val:.3f})",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Interpolated Precision")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    return fig


def compute_confusion_matrix_topk(
    all_retrieved_labels: List[List[str]],
    query_labels: List[str],
    class_names: Optional[Sequence[str]] = None,
    top_k: int = 10,
) -> Tuple[np.ndarray, List[str]]:
    """Tính ma trận nhầm lẫn (Confusion Matrix) Top-K giữa nhãn truy vấn và nhãn trả về.

    Hàng là nhãn ground-truth của ảnh truy vấn; cột là phân bố nhãn của `top_k` ảnh trả về.
    """
    if (
        not query_labels
        or not all_retrieved_labels
        or len(all_retrieved_labels) != len(query_labels)
    ):
        raise EvaluationDataError("Dữ liệu tính Confusion Matrix rỗng hoặc không khớp độ dài.")
    if top_k <= 0:
        raise EvaluationDataError("Tham số top_k phải lớn hơn 0.")

    if class_names is not None:
        classes = list(class_names)
    else:
        seen = set(query_labels)
        for ret in all_retrieved_labels:
            seen.update(ret[:top_k])
        classes = sorted(seen)

    if not classes:
        raise EvaluationDataError("Danh sách tên lớp rỗng.")

    idx_map = {name: idx for idx, name in enumerate(classes)}
    n_cls = len(classes)
    matrix = np.zeros((n_cls, n_cls), dtype=np.float64)

    for retrieved, q_label in zip(all_retrieved_labels, query_labels):
        if q_label not in idx_map:
            continue
        row = idx_map[q_label]
        for pred_label in retrieved[:top_k]:
            if pred_label in idx_map:
                matrix[row, idx_map[pred_label]] += 1.0

    return matrix, classes


def plot_confusion_matrix_topk(
    matrix: np.ndarray,
    class_names: Sequence[str],
    normalize: bool = True,
    title: str = "Ma trận nhầm lẫn Top-K theo lớp (Confusion Matrix)",
) -> Figure:
    """Vẽ heatmap ma trận nhầm lẫn Top-K kèm chú thích giá trị trong từng ô."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise EvaluationDataError("Ma trận nhầm lẫn phải là ma trận vuông khác rỗng.")
    if len(class_names) != arr.shape[0]:
        raise EvaluationDataError("Số tên lớp không khớp với kích thước ma trận nhầm lẫn.")

    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        display_mat = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0)
        vmax = 1.0
    else:
        display_mat = arr
        vmax = float(np.max(display_mat)) if np.max(display_mat) > 0 else 1.0

    size = max(7.0, 0.72 * len(class_names) + 1.8)
    fig, ax = plt.subplots(figsize=(size, size * 0.86))
    im = ax.imshow(display_mat, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = 0.5 * vmax
    for i in range(display_mat.shape[0]):
        for j in range(display_mat.shape[1]):
            val = display_mat[i, j]
            text = f"{val:.2f}" if normalize else f"{int(round(val))}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if val > thresh else "black",
            )

    ax.set_xlabel("Nhãn ảnh trả về (Top-K)")
    ax.set_ylabel("Nhãn truy vấn (Ground-Truth)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def compute_pca_2d(vectors: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Chiếu tuyến tính dữ liệu xuống không gian thấp chiều bằng PCA (SVD trên NumPy)."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise EvaluationDataError("Cần ma trận 2D có ít nhất 2 mẫu để chiếu PCA.")
    if not np.all(np.isfinite(x)):
        raise EvaluationDataError("Ma trận vector chứa giá trị NaN/Inf.")
    if n_components <= 0:
        raise EvaluationDataError("n_components phải lớn hơn 0.")

    x_centered = x - np.mean(x, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_centered, full_matrices=False)
    k = min(int(n_components), u.shape[1])
    proj = u[:, :k] * s[:k]
    if k < n_components:
        pad = np.zeros((x.shape[0], n_components - k), dtype=np.float64)
        proj = np.hstack([proj, pad])
    return proj


def _binary_search_perplexity(
    sq_dists: np.ndarray,
    target_perplexity: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> np.ndarray:
    """Tìm ma trận xác suất có điều kiện P_{j|i} khớp `target_perplexity` (t-SNE)."""
    n = sq_dists.shape[0]
    p_cond = np.zeros((n, n), dtype=np.float64)
    log_u = np.log(target_perplexity)

    for i in range(n):
        betamin = -np.inf
        betamax = np.inf
        beta = 1.0
        di = sq_dists[i].copy()
        di[i] = np.inf

        for _ in range(max_iter):
            p_i = np.exp(-di * beta)
            sum_p = float(np.sum(p_i))
            if sum_p <= 1e-12:
                p_i = np.zeros(n, dtype=np.float64)
                p_i[np.argmin(di)] = 1.0
                break
            p_i = p_i / sum_p
            nz = p_i > 1e-12
            entropy = -float(np.sum(p_i[nz] * np.log(p_i[nz])))
            h_diff = entropy - log_u
            if abs(h_diff) < tol:
                break
            if h_diff > 0:
                betamin = beta
                beta = beta * 2.0 if np.isinf(betamax) else 0.5 * (beta + betamax)
            else:
                betamax = beta
                beta = beta * 0.5 if np.isinf(betamin) else 0.5 * (beta + betamin)

        p_cond[i] = p_i
    return p_cond


def compute_tsne_2d(
    vectors: np.ndarray,
    perplexity: float = 30.0,
    n_iter: int = 300,
    learning_rate: float = 200.0,
    pca_dim: int = 50,
    random_state: int = 42,
) -> np.ndarray:
    """Tự cài đặt thuật toán t-SNE 2D (van der Maaten & Hinton, 2008) thuần NumPy.

    Args:
        vectors: Ma trận vector đặc trưng 2D shape `(N, D)` (`N >= 4`).
        perplexity: Số láng giềng hiệu dụng (tự điều chỉnh < `(N - 1) / 3`).
        n_iter: Số vòng tối ưu gradient descent.
        learning_rate: Tốc độ học.
        pca_dim: Giảm chiều sơ bộ bằng PCA trước khi chạy t-SNE để tăng tốc.
        random_state: Seed cố định giúp kết quả tái lập.

    Returns:
        Ma trận tọa độ 2D shape `(N, 2)` dtype `np.float32`.
    """
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 4:
        raise EvaluationDataError("t-SNE yêu cầu ma trận 2D có ít nhất 4 mẫu dữ liệu.")
    if not np.all(np.isfinite(x)):
        raise EvaluationDataError("Ma trận vector đầu vào chứa giá trị NaN/Inf.")
    if perplexity <= 0.0 or n_iter <= 0 or learning_rate <= 0.0:
        raise EvaluationDataError("perplexity, n_iter và learning_rate phải lớn hơn 0.")

    n = x.shape[0]
    eff_perp = min(float(perplexity), max(1.5, (n - 1) / 3.0))

    # Giảm chiều sơ bộ bằng PCA để loại nhiễu và tăng tốc tính toán khoảng cách
    if x.shape[1] > pca_dim and n > pca_dim:
        x_work = compute_pca_2d(x, n_components=pca_dim)
    else:
        x_work = x - np.mean(x, axis=0, keepdims=True)

    sum_x = np.sum(x_work * x_work, axis=1, keepdims=True)
    sq_dists = np.maximum(0.0, sum_x + sum_x.T - 2.0 * (x_work @ x_work.T))

    p_cond = _binary_search_perplexity(sq_dists, eff_perp)
    p = (p_cond + p_cond.T) / (2.0 * n)
    p = np.maximum(p, 1e-12)
    np.fill_diagonal(p, 0.0)

    # Khởi tạo từ PCA 2D tỉ lệ nhỏ (giúp hội tụ nhanh và bảo toàn cấu trúc toàn cục)
    init_pca = compute_pca_2d(x_work, n_components=2)
    init_std = float(np.std(init_pca))
    rng = np.random.default_rng(random_state)
    if init_std > 1e-12:
        y = (init_pca / init_std) * 0.01 + rng.normal(0.0, 1e-4, size=(n, 2))
    else:
        y = rng.normal(0.0, 1e-4, size=(n, 2))

    iy = np.zeros_like(y)
    gains = np.ones_like(y)
    exaggeration_steps = min(100, n_iter // 3)
    p_exag = p * 4.0

    for step in range(n_iter):
        sum_y = np.sum(y * y, axis=1, keepdims=True)
        num = 1.0 / (1.0 + np.maximum(0.0, sum_y + sum_y.T - 2.0 * (y @ y.T)))
        np.fill_diagonal(num, 0.0)
        denom = float(np.sum(num))
        if denom <= 1e-12:
            break
        q = np.maximum(num / denom, 1e-12)

        p_curr = p_exag if step < exaggeration_steps else p
        pq_diff = (p_curr - q) * num
        grad = 4.0 * (np.diag(np.sum(pq_diff, axis=1)) - pq_diff) @ y

        momentum = 0.5 if step < 50 else 0.8
        same_sign = (grad > 0.0) != (iy > 0.0)
        gains = np.where(same_sign, gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, 0.01)

        iy = momentum * iy - learning_rate * (gains * grad)
        y = y + iy
        y = y - np.mean(y, axis=0, keepdims=True)

    return y.astype(np.float32)


def plot_embedding_2d(
    coords: np.ndarray,
    labels: Sequence[str],
    title: str = "Trực quan hóa không gian vector đặc trưng 2D (t-SNE)",
    show_centroids: bool = True,
) -> Figure:
    """Vẽ biểu đồ scatter 2D phân màu theo lớp kèm nhãn tâm cụm."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise EvaluationDataError("coords phải là mảng 2D có shape (N, 2).")
    if len(labels) != pts.shape[0]:
        raise EvaluationDataError("Số lượng labels không khớp với số điểm tọa độ.")

    classes = sorted(set(labels))
    cmap = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(9, 6.5))

    label_arr = np.asarray(list(labels))
    for idx, cls_name in enumerate(classes):
        mask = label_arr == cls_name
        color = cmap(idx % cmap.N)
        ax.scatter(
            pts[mask, 0],
            pts[mask, 1],
            s=26,
            alpha=0.72,
            color=color,
            label=cls_name,
            edgecolors="none",
        )
        if show_centroids and np.any(mask):
            cx, cy = np.mean(pts[mask], axis=0)
            ax.scatter([cx], [cy], s=110, color=color, edgecolors="black", linewidths=1.2, zorder=5)
            ax.text(
                cx,
                cy,
                cls_name,
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.75, edgecolor="none"),
                zorder=6,
            )

    ax.set_xlabel("Chiều 1")
    ax.set_ylabel("Chiều 2")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)
    fig.tight_layout()
    return fig
