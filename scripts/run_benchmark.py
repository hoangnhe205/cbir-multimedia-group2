"""Script chạy benchmark tự động trên 10 lớp Corel-1K & xuất CSV + biểu đồ so sánh.

Phụ trách: Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feat/v2-prf-benchmark`.

So sánh thực nghiệm (leave-one-out):
1. Đơn đặc trưng: HSV (512d), LBP (26d), HOG (1764d)
2. Đa đặc trưng Early Fusion (0.4, 0.3, 0.3)
3. Đa đặc trưng Late Fusion (tổ hợp tuyến tính điểm cosine từng nhánh)
4. Early Fusion + Pseudo-Relevance Feedback (PRF tự động Top-K)
5. Early Fusion + Rocchio Relevance Feedback (mô phỏng Vòng 1 & Vòng 2)
6. Early Fusion + Linear SVM Feedback (Vòng 1)
7. CLIP (tùy chọn — tự động chạy nếu tồn tại `data/index/cbir_clip.faiss`)

Cách chạy:
    python -m scripts.run_benchmark --dataset data/full_dataset --out-dir data/benchmark --top-k 10
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.features.color import extract_hsv_histogram
from core.features.fusion import DEFAULT_WEIGHTS, fuse_features, validate_weights
from core.features.shape import extract_hog_features
from core.features.texture import extract_lbp_features
from core.feedback.rocchio import pseudo_relevance_feedback, rocchio_update
from core.feedback.svm_rf import LinearSVMFeedback
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
from core.indexing.indexer import FaissIndexer
from evaluation.metrics import average_precision, precision_at_k, recall_at_k
from evaluation.visualize import (
    compute_confusion_matrix_topk,
    compute_precision_recall_curve,
    compute_tsne_2d,
    plot_confusion_matrix_topk,
    plot_embedding_2d,
    plot_precision_recall_curve,
)


def _extract_dataset_features(
    dataset_dir: Path,
    weights: Tuple[float, float, float],
) -> Tuple[Dict[str, np.ndarray], List[str], List[str]]:
    """Trích xuất một lượt HSV, LBP, HOG và Early Fusion cho toàn bộ ảnh hợp lệ."""
    image_files = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_files:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong '{dataset_dir}'.")

    hsv_list: List[np.ndarray] = []
    lbp_list: List[np.ndarray] = []
    hog_list: List[np.ndarray] = []
    fused_list: List[np.ndarray] = []
    labels: List[str] = []
    paths: List[str] = []

    skipped = 0
    for img_path in image_files:
        try:
            img_rgb = load_and_preprocess_image(img_path, filename=img_path.name)
            c_vec = extract_hsv_histogram(img_rgb)
            t_vec = extract_lbp_features(img_rgb)
            s_vec = extract_hog_features(img_rgb)
            f_vec = fuse_features(c_vec, t_vec, s_vec, weights=weights)
        except Exception:
            skipped += 1
            continue

        label = img_path.parent.name if img_path.parent != dataset_dir else img_path.stem.split("_")[-1]
        hsv_list.append(c_vec)
        lbp_list.append(t_vec)
        hog_list.append(s_vec)
        fused_list.append(f_vec)
        labels.append(label)
        paths.append(str(img_path))

    print(f"[BENCHMARK] Extracted {len(labels)} images (skipped {skipped}).")
    feats = {
        "hsv": np.ascontiguousarray(np.vstack(hsv_list), dtype=np.float32),
        "lbp": np.ascontiguousarray(np.vstack(lbp_list), dtype=np.float32),
        "hog": np.ascontiguousarray(np.vstack(hog_list), dtype=np.float32),
        "fused": np.ascontiguousarray(np.vstack(fused_list), dtype=np.float32),
    }
    return feats, labels, paths


def _select_query_indices(labels: Sequence[str], max_per_class: int) -> List[int]:
    """Chọn chỉ số truy vấn cân bằng theo lớp (0 = lấy toàn bộ)."""
    if max_per_class <= 0:
        return list(range(len(labels)))
    by_class: Dict[str, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        by_class[lbl].append(idx)
    selected: List[int] = []
    for cls_name in sorted(by_class.keys()):
        selected.extend(by_class[cls_name][:max_per_class])
    return selected


def _evaluate_method_from_scores(
    score_matrix: np.ndarray,
    all_labels: Sequence[str],
    query_indices: Sequence[int],
    top_k: int,
    class_counts: Dict[str, int],
    elapsed_ms: float,
) -> Dict[str, Any]:
    """Tính P@K, R@K, AP, mAP (leave-one-out) từ ma trận điểm tương đồng `(Q, N)`."""
    retrieved_all: List[List[str]] = []
    query_lbls: List[str] = []
    p_list: List[float] = []
    r_list: List[float] = []
    ap_list: List[float] = []
    per_class: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"p": [], "r": [], "ap": []})

    for q_pos, q_idx in enumerate(query_indices):
        row_scores = score_matrix[q_pos].copy()
        row_scores[q_idx] = -np.inf  # leave-one-out: loại bỏ chính ảnh truy vấn
        order = np.argsort(-row_scores)
        rank_labels = [all_labels[i] for i in order[:-1]]
        q_label = all_labels[q_idx]
        total_rel = max(1, class_counts[q_label] - 1)

        p_val = precision_at_k(rank_labels, q_label, top_k)
        r_val = recall_at_k(rank_labels, q_label, total_rel, top_k)
        ap_val = average_precision(rank_labels, q_label)

        retrieved_all.append(rank_labels)
        query_lbls.append(q_label)
        p_list.append(p_val)
        r_list.append(r_val)
        ap_list.append(ap_val)
        per_class[q_label]["p"].append(p_val)
        per_class[q_label]["r"].append(r_val)
        per_class[q_label]["ap"].append(ap_val)

    return {
        "precision": float(np.mean(p_list)),
        "recall": float(np.mean(r_list)),
        "map": float(np.mean(ap_list)),
        "avg_ms": float(elapsed_ms / max(1, len(query_indices))),
        "per_class": {
            cls: {
                "count": len(vals["p"]),
                "precision": float(np.mean(vals["p"])),
                "recall": float(np.mean(vals["r"])),
                "map": float(np.mean(vals["ap"])),
            }
            for cls, vals in sorted(per_class.items())
        },
        "retrieved_all": retrieved_all,
        "query_labels": query_lbls,
    }


def _evaluate_iterative_feedback(
    vectors: np.ndarray,
    all_labels: Sequence[str],
    query_indices: Sequence[int],
    top_k: int,
    class_counts: Dict[str, int],
    mode: str,
    prf_k: int = 5,
    rounds: int = 1,
) -> Dict[str, Any]:
    """Đánh giá PRF / Rocchio / Linear SVM qua `rounds` vòng (leave-one-out)."""
    retrieved_all: List[List[str]] = []
    query_lbls: List[str] = []
    p_list: List[float] = []
    r_list: List[float] = []
    ap_list: List[float] = []
    per_class: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"p": [], "r": [], "ap": []})

    t0 = time.perf_counter()
    for q_idx in query_indices:
        q_vec = vectors[q_idx].copy()
        q_label = all_labels[q_idx]
        total_rel = max(1, class_counts[q_label] - 1)

        for _ in range(rounds):
            scores = vectors @ q_vec
            scores[q_idx] = -np.inf
            top_ids = np.argsort(-scores)[:top_k]

            if mode == "prf":
                cand_vecs = [vectors[i] for i in top_ids]
                q_vec = pseudo_relevance_feedback(q_vec, cand_vecs, top_k=prf_k)
            elif mode == "rocchio":
                rel_vecs = [vectors[i] for i in top_ids if all_labels[i] == q_label]
                irrel_vecs = [vectors[i] for i in top_ids if all_labels[i] != q_label]
                if rel_vecs or irrel_vecs:
                    q_vec = rocchio_update(q_vec, rel_vecs, irrel_vecs)
            elif mode == "svm":
                rel_vecs = [vectors[i] for i in top_ids if all_labels[i] == q_label]
                irrel_vecs = [vectors[i] for i in top_ids if all_labels[i] != q_label]
                if rel_vecs or irrel_vecs:
                    svm = LinearSVMFeedback(c_reg=1.0, learning_rate=0.1, epochs=120)
                    svm.fit(rel_vecs, irrel_vecs, query_vector=q_vec)
                    q_vec = svm.get_query_vector()
            else:
                raise ValueError(f"Chế độ feedback không hỗ trợ: {mode}")

        final_scores = vectors @ q_vec
        final_scores[q_idx] = -np.inf
        order = np.argsort(-final_scores)
        rank_labels = [all_labels[i] for i in order[:-1]]

        p_val = precision_at_k(rank_labels, q_label, top_k)
        r_val = recall_at_k(rank_labels, q_label, total_rel, top_k)
        ap_val = average_precision(rank_labels, q_label)

        retrieved_all.append(rank_labels)
        query_lbls.append(q_label)
        p_list.append(p_val)
        r_list.append(r_val)
        ap_list.append(ap_val)
        per_class[q_label]["p"].append(p_val)
        per_class[q_label]["r"].append(r_val)
        per_class[q_label]["ap"].append(ap_val)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "precision": float(np.mean(p_list)),
        "recall": float(np.mean(r_list)),
        "map": float(np.mean(ap_list)),
        "avg_ms": float(elapsed_ms / max(1, len(query_indices))),
        "per_class": {
            cls: {
                "count": len(vals["p"]),
                "precision": float(np.mean(vals["p"])),
                "recall": float(np.mean(vals["r"])),
                "map": float(np.mean(vals["ap"])),
            }
            for cls, vals in sorted(per_class.items())
        },
        "retrieved_all": retrieved_all,
        "query_labels": query_lbls,
    }


def _plot_summary_comparison(summary_rows: List[Dict[str, Any]], top_k: int, out_path: Path) -> None:
    """Vẽ biểu đồ cột nhóm so sánh P@K, R@K và mAP giữa các phương pháp."""
    names = [r["method"] for r in summary_rows]
    p_vals = [r["precision"] for r in summary_rows]
    r_vals = [r["recall"] for r in summary_rows]
    map_vals = [r["map"] for r in summary_rows]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(10.0, len(names) * 1.45), 5.6))

    b1 = ax.bar(x - width, p_vals, width, label=f"Precision@{top_k}", color="#1f77b4")
    b2 = ax.bar(x, r_vals, width, label=f"Recall@{top_k}", color="#ff7f0e")
    b3 = ax.bar(x + width, map_vals, width, label="mAP", color="#2ca02c")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title(f"So sánh hiệu năng CBIR trên tập Corel-1K (Top-{top_k})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_benchmark(
    dataset_dir: Path,
    out_dir: Path,
    top_k: int = 10,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    max_queries_per_class: int = 0,
    prf_k: int = 5,
    clip_index_path: Optional[Path] = None,
    clip_meta_path: Optional[Path] = None,
    skip_tsne: bool = False,
) -> List[Dict[str, Any]]:
    """Chạy toàn bộ benchmark Corel-1K và lưu bảng CSV + biểu đồ trực quan."""
    norm_w = validate_weights(weights)
    out_dir.mkdir(parents=True, exist_ok=True)

    feats, all_labels, _ = _extract_dataset_features(dataset_dir, norm_w)
    class_counts: Dict[str, int] = defaultdict(int)
    for lbl in all_labels:
        class_counts[lbl] += 1
    query_indices = _select_query_indices(all_labels, max_queries_per_class)
    class_names = sorted(class_counts.keys())

    print(
        f"[BENCHMARK] Queries={len(query_indices)}/{len(all_labels)} | Classes={len(class_names)} "
        f"| Top-K={top_k} | Weights={tuple(round(w, 3) for w in norm_w)}"
    )

    results: Dict[str, Dict[str, Any]] = {}

    # 1. Đơn đặc trưng & Early Fusion
    sim_cache: Dict[str, np.ndarray] = {}
    for key, name in [
        ("hsv", "HSV Only"),
        ("lbp", "LBP Only"),
        ("hog", "HOG Only"),
        ("fused", "Early Fusion"),
    ]:
        t0 = time.perf_counter()
        mat = feats[key]
        sim_mat = mat[query_indices] @ mat.T
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sim_cache[key] = sim_mat
        results[name] = _evaluate_method_from_scores(
            sim_mat, all_labels, query_indices, top_k, class_counts, elapsed_ms
        )

    # 2. Late Fusion (tổ hợp tuyến tính điểm Cosine từ 3 nhánh độc lập)
    t0 = time.perf_counter()
    late_sim = norm_w[0] * sim_cache["hsv"] + norm_w[1] * sim_cache["lbp"] + norm_w[2] * sim_cache["hog"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    results["Late Fusion"] = _evaluate_method_from_scores(
        late_sim, all_labels, query_indices, top_k, class_counts, elapsed_ms
    )

    # 3. Pseudo-Relevance Feedback (tự động) & Rocchio (Vòng 1, Vòng 2) & Linear SVM
    results[f"Early + PRF (Top-{prf_k})"] = _evaluate_iterative_feedback(
        feats["fused"], all_labels, query_indices, top_k, class_counts, mode="prf", prf_k=prf_k, rounds=1
    )
    results["Early + Rocchio (R1)"] = _evaluate_iterative_feedback(
        feats["fused"], all_labels, query_indices, top_k, class_counts, mode="rocchio", rounds=1
    )
    results["Early + Rocchio (R2)"] = _evaluate_iterative_feedback(
        feats["fused"], all_labels, query_indices, top_k, class_counts, mode="rocchio", rounds=2
    )
    # SVM dùng tập con tối đa 20 ảnh/lớp nếu chạy full 1000 ảnh để đảm bảo tốc độ nhanh hợp lý
    svm_q_indices = (
        query_indices
        if max_queries_per_class > 0 and max_queries_per_class <= 20
        else _select_query_indices(all_labels, 20)
    )
    results["Early + SVM RF (R1)"] = _evaluate_iterative_feedback(
        feats["fused"], all_labels, svm_q_indices, top_k, class_counts, mode="svm", rounds=1
    )

    # 4. Optional CLIP index (nếu thành viên khác đã xây dựng `cbir_clip.faiss`)
    clip_idx = clip_index_path or Path("data/index/cbir_clip.faiss")
    clip_meta = clip_meta_path or Path("data/index/metadata_clip.pkl")
    if clip_idx.exists() and clip_meta.exists():
        try:
            indexer = FaissIndexer(dimension=512)
            indexer.load_index(clip_idx, clip_meta)
            clip_vecs = np.vstack([indexer.get_vector_by_id(i) for i in range(indexer.get_total_images())])
            clip_labels = [str(m["label"]) for m in indexer.metadata]
            clip_counts: Dict[str, int] = defaultdict(int)
            for lbl in clip_labels:
                clip_counts[lbl] += 1
            clip_q = _select_query_indices(clip_labels, max_queries_per_class)
            t0 = time.perf_counter()
            clip_sim = clip_vecs[clip_q] @ clip_vecs.T
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results["CLIP"] = _evaluate_method_from_scores(
                clip_sim, clip_labels, clip_q, top_k, clip_counts, elapsed_ms
            )
        except Exception as exc:
            print(f"[BENCHMARK] Bỏ qua CLIP index ({exc}).")
    else:
        print(f"[BENCHMARK] Không thấy '{clip_idx}' — bỏ qua cột CLIP (sẽ tự động chạy khi có index CLIP).")

    # 5. Xuất CSV tổng hợp & theo lớp
    summary_rows: List[Dict[str, Any]] = []
    summary_csv = out_dir / "benchmark_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", f"precision_at_{top_k}", f"recall_at_{top_k}", "map", "avg_ms"])
        for method_name, res in results.items():
            row = {
                "method": method_name,
                "precision": res["precision"],
                "recall": res["recall"],
                "map": res["map"],
                "avg_ms": res["avg_ms"],
            }
            summary_rows.append(row)
            writer.writerow(
                [method_name, f"{res['precision']:.4f}", f"{res['recall']:.4f}", f"{res['map']:.4f}", f"{res['avg_ms']:.2f}"]
            )

    per_class_csv = out_dir / "benchmark_per_class.csv"
    with per_class_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "class_label", "num_queries", f"precision_at_{top_k}", f"recall_at_{top_k}", "map"])
        for method_name, res in results.items():
            for cls_name, vals in res["per_class"].items():
                writer.writerow(
                    [
                        method_name,
                        cls_name,
                        vals["count"],
                        f"{vals['precision']:.4f}",
                        f"{vals['recall']:.4f}",
                        f"{vals['map']:.4f}",
                    ]
                )

    # 6. Vẽ các biểu đồ so sánh & đánh giá chuyên sâu
    _plot_summary_comparison(summary_rows, top_k, out_dir / "benchmark_comparison.png")

    pr_curves = {}
    for key_name in ["HSV Only", "LBP Only", "HOG Only", "Early Fusion", "Late Fusion", "Early + Rocchio (R2)"]:
        if key_name in results:
            r_grid, p_curve, map_v = compute_precision_recall_curve(
                results[key_name]["retrieved_all"], results[key_name]["query_labels"]
            )
            pr_curves[key_name] = (r_grid, p_curve, map_v)
    fig_pr = plot_precision_recall_curve(pr_curves, title="Đường cong Precision-Recall trên Corel-1K")
    fig_pr.savefig(out_dir / "pr_curve.png", dpi=150)
    plt.close(fig_pr)

    cm, cm_classes = compute_confusion_matrix_topk(
        results["Early Fusion"]["retrieved_all"],
        results["Early Fusion"]["query_labels"],
        class_names=class_names,
        top_k=top_k,
    )
    fig_cm = plot_confusion_matrix_topk(
        cm, cm_classes, normalize=True, title=f"Confusion Matrix Top-{top_k} (Early Fusion — Corel-1K)"
    )
    fig_cm.savefig(out_dir / "confusion_matrix_topk.png", dpi=150)
    plt.close(fig_cm)

    if not skip_tsne:
        # Dùng toàn bộ vector Early Fusion (<= 500 mẫu cân bằng để t-SNE hội tụ sắc nét & nhanh)
        tsne_idx = _select_query_indices(all_labels, 50) if len(all_labels) > 500 else list(range(len(all_labels)))
        tsne_coords = compute_tsne_2d(feats["fused"][tsne_idx], perplexity=25.0, n_iter=300, random_state=42)
        tsne_labels = [all_labels[i] for i in tsne_idx]
        fig_tsne = plot_embedding_2d(
            tsne_coords,
            tsne_labels,
            title="Phân bố cụm đặc trưng Early Fusion trên Corel-1K (t-SNE 2D)",
        )
        fig_tsne.savefig(out_dir / "tsne_corel1k.png", dpi=150)
        plt.close(fig_tsne)

    print("\n=== BENCHMARK SUMMARY ===")
    for row in summary_rows:
        print(
            f"{row['method']:<24} | P@{top_k}={row['precision']:.4f} "
            f"| R@{top_k}={row['recall']:.4f} | mAP={row['map']:.4f} | {row['avg_ms']:.2f} ms/q"
        )
    print(f"\n[BENCHMARK] Saved CSV & plots to: {out_dir}")
    return summary_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy benchmark tự động trên Corel-1K cho hệ thống CBIR.")
    parser.add_argument("--dataset", type=str, default="data/full_dataset", help="Thư mục dữ liệu ảnh.")
    parser.add_argument("--out-dir", type=str, default="data/benchmark", help="Thư mục xuất CSV và biểu đồ.")
    parser.add_argument("--top-k", type=int, default=10, help="Giá trị K đánh giá P@K / R@K / Confusion Matrix.")
    parser.add_argument("--weights", type=float, nargs=3, default=list(DEFAULT_WEIGHTS), metavar=("W_HSV", "W_LBP", "W_HOG"))
    parser.add_argument("--max-queries-per-class", type=int, default=0, help="Số truy vấn tối đa mỗi lớp (0 = tất cả).")
    parser.add_argument("--prf-k", type=int, default=5, help="Số ảnh Top-K dùng cho Pseudo-Relevance Feedback.")
    parser.add_argument("--skip-tsne", action="store_true", help="Bỏ qua vẽ biểu đồ t-SNE 2D.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(
        dataset_dir=Path(args.dataset),
        out_dir=Path(args.out_dir),
        top_k=args.top_k,
        weights=(args.weights[0], args.weights[1], args.weights[2]),
        max_queries_per_class=args.max_queries_per_class,
        prf_k=args.prf_k,
        skip_tsne=args.skip_tsne,
    )
