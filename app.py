"""Tầng Giao diện (UI) Streamlit cho hệ thống CBIR đa đặc trưng kết hợp Relevance Feedback.

Đồ án môn Đa phương tiện - Nhóm 2 (65HTTT).
Phụ trách: Nguyễn Việt Hoàng (2351160522 - Trưởng nhóm) - nhánh `main` / `feature/ui-integration`.

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

from core.errors import CBIRError, InvalidFeedbackError
from core.features.fusion import DEFAULT_WEIGHTS, FUSED_DIM, extract_all_features, validate_weights
from core.feedback.rocchio import rocchio_update
from core.image_utils import load_and_preprocess_image
from core.indexing.indexer import FaissIndexer
from evaluation.metrics import (
    average_precision,
    evaluate_feedback_rounds,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "data" / "sample_images"
INDEX_FILE = PROJECT_ROOT / "data" / "index" / "cbir.faiss"
METADATA_FILE = PROJECT_ROOT / "data" / "index" / "metadata.pkl"


def _init_session_state() -> None:
    """Khởi tạo các khóa trạng thái chuẩn trong `st.session_state`."""
    defaults: Dict[str, Any] = {
        "indexer": None,
        "index_mode": "Mock (Ảnh mẫu)",
        "query_image_bytes": None,
        "query_filename": None,
        "query_vector": None,
        "search_results": [],
        "feedback_round": 0,
        "rounds_metrics": {
            0: {"precision": 0.58, "recall": 0.42, "map": 0.60},
            1: {"precision": 0.72, "recall": 0.56, "map": 0.74},
            2: {"precision": 0.83, "recall": 0.68, "map": 0.85},
        },
        "last_weights": DEFAULT_WEIGHTS,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _get_indexer() -> FaissIndexer:
    """Lấy hoặc khởi tạo `FaissIndexer` (tự động fallback sang chế độ Mock nếu chưa có file index)."""
    if st.session_state["indexer"] is None:
        indexer = FaissIndexer(dimension=FUSED_DIM)
        try:
            indexer.load_index(INDEX_FILE, METADATA_FILE)
            st.session_state["index_mode"] = "FAISS Index (Thực tế)"
        except CBIRError:
            # Chưa có file .faiss/.pkl -> sử dụng danh mục ảnh mẫu trong data/sample_images/
            st.session_state["index_mode"] = "Mock (data/sample_images)"
        st.session_state["indexer"] = indexer
    return st.session_state["indexer"]


def _reset_search_session() -> None:
    """Đặt lại kết quả tìm kiếm và vòng phản hồi về trạng thái ban đầu."""
    st.session_state["query_vector"] = None
    st.session_state["search_results"] = []
    st.session_state["feedback_round"] = 0


def _render_sidebar(indexer: FaissIndexer) -> Tuple[Tuple[float, float, float], int, Tuple[float, float, float]]:
    """Hiển thị thanh bên cấu hình trọng số đặc trưng, Top-K và tham số Rocchio."""
    st.sidebar.title("Cấu hình CBIR")
    st.sidebar.caption("Nhóm 2 - 65HTTT | Đa phương tiện")

    st.sidebar.subheader("1. Trọng số đa đặc trưng")
    w_hsv = st.sidebar.slider("Màu sắc (HSV Histogram)", 0.0, 1.0, 0.40, 0.05)
    w_lbp = st.sidebar.slider("Kết cấu (LBP)", 0.0, 1.0, 0.30, 0.05)
    w_hog = st.sidebar.slider("Hình dạng (HOG)", 0.0, 1.0, 0.30, 0.05)

    weights_raw = (w_hsv, w_lbp, w_hog)
    try:
        norm_w = validate_weights(weights_raw)
        st.sidebar.info(
            f"Trọng số chuẩn hóa (BR03):\n"
            f"- HSV: `{norm_w[0]:.2f}` | LBP: `{norm_w[1]:.2f}` | HOG: `{norm_w[2]:.2f}`"
        )
    except CBIRError as exc:
        st.sidebar.error(f"{exc.code}: {exc.message}")

    st.sidebar.subheader("2. Tham số tìm kiếm")
    total_imgs = max(1, indexer.get_total_images())
    default_k = min(6, total_imgs)
    top_k = st.sidebar.slider("Số lượng ảnh trả về (Top-K)", min_value=1, max_value=max(20, total_imgs), value=default_k)

    with st.sidebar.expander("3. Tham số Rocchio (BR05)", expanded=False):
        alpha = st.number_input("Alpha (Truy vấn gốc)", min_value=0.0, max_value=2.0, value=1.0, step=0.05)
        beta = st.number_input("Beta (Ảnh Relevant)", min_value=0.0, max_value=2.0, value=0.75, step=0.05)
        gamma = st.number_input("Gamma (Ảnh Irrelevant)", min_value=0.0, max_value=2.0, value=0.15, step=0.05)

    st.sidebar.divider()
    st.sidebar.markdown(f"**Chế độ chỉ mục:** `{st.session_state['index_mode']}`")
    st.sidebar.markdown(f"**Số ảnh trong kho:** `{indexer.get_total_images()}`")
    st.sidebar.markdown(f"**Vòng phản hồi hiện tại:** `Vòng {st.session_state['feedback_round']}`")

    if st.sidebar.button("Làm mới phiên tìm kiếm", use_container_width=True):
        _reset_search_session()
        st.rerun()

    return weights_raw, top_k, (float(alpha), float(beta), float(gamma))


def _render_search_tab(
    indexer: FaissIndexer,
    weights_raw: Tuple[float, float, float],
    top_k: int,
    rocchio_params: Tuple[float, float, float],
) -> None:
    """Tab 1: Tải ảnh truy vấn, tìm kiếm Top-K và phản hồi tương tác nhiều vòng (Rocchio)."""
    st.subheader("Tải ảnh truy vấn (Hỗ trợ JPG, JPEG, PNG - tối đa 10MB)")

    col_upload, col_sample = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Chọn ảnh truy vấn từ máy tính",
            type=["jpg", "jpeg", "png"],
            help="Ảnh sẽ được chuẩn hóa về RGB 256x256 trước khi trích xuất đặc trưng.",
        )

    sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.png")) if SAMPLE_IMAGES_DIR.exists() else []
    with col_sample:
        sample_names = ["(Không dùng ảnh mẫu)"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Hoặc chọn nhanh ảnh mẫu để test:", sample_names)

    query_source: Optional[Any] = None
    query_name: Optional[str] = None
    if uploaded_file is not None:
        query_source = uploaded_file.getvalue()
        query_name = uploaded_file.name
    elif selected_sample != "(Không dùng ảnh mẫu)":
        sample_path = SAMPLE_IMAGES_DIR / selected_sample
        if sample_path.exists():
            query_source = sample_path.read_bytes()
            query_name = sample_path.name

    if query_source is not None and query_name is not None:
        st.session_state["query_image_bytes"] = query_source
        st.session_state["query_filename"] = query_name

    if st.session_state["query_image_bytes"] is not None:
        col_preview, col_action = st.columns([1, 2])
        with col_preview:
            st.image(
                st.session_state["query_image_bytes"],
                caption=f"Ảnh truy vấn: {st.session_state['query_filename']}",
                width=220,
            )
        with col_action:
            st.markdown("Nhấn nút bên dưới để trích xuất đa đặc trưng **(HSV + LBP + HOG)** và truy vấn Top-K trên FAISS.")
            if st.button("Tìm kiếm ảnh tương tự (Vòng 0)", type="primary"):
                try:
                    # TODO: Nguyễn Việt Hoàng (2351160522) bổ sung đo thời gian phản hồi thực tế (ms) để kiểm chứng NFR01.
                    img_rgb = load_and_preprocess_image(
                        st.session_state["query_image_bytes"],
                        filename=st.session_state["query_filename"],
                    )
                    query_vec = extract_all_features(img_rgb, weights=weights_raw)
                    results = indexer.search(query_vec, top_k=top_k)

                    st.session_state["query_vector"] = query_vec
                    st.session_state["search_results"] = results
                    st.session_state["feedback_round"] = 0
                    st.session_state["last_weights"] = weights_raw
                    st.success(f"Tìm thấy {len(results)} ảnh tương tự (Vòng 0 - Chế độ Skeleton/Mock).")
                except CBIRError as exc:
                    st.error(f"Lỗi [{exc.code}]: {exc.message}")
    else:
        st.info("Vui lòng tải lên một ảnh JPG/PNG hoặc chọn ảnh mẫu ở góc phải để bắt đầu tìm kiếm.")

    st.divider()

    # Hiển thị lưới kết quả & đánh dấu Relevant / Irrelevant
    results: List[Dict[str, Any]] = st.session_state.get("search_results", [])
    if not results:
        st.caption("Chưa có kết quả tìm kiếm. Hãy chọn ảnh truy vấn và nhấn 'Tìm kiếm ảnh tương tự'.")
        return

    current_round = st.session_state["feedback_round"]
    st.subheader(f"Kết quả tìm kiếm Top-{len(results)} (Vòng phản hồi: {current_round})")
    st.caption(
        "Đánh dấu **Relevant (Phù hợp)** hoặc **Irrelevant (Không phù hợp)** trên từng ảnh, "
        "sau đó nhấn **Cập nhật tìm kiếm (Rocchio)** để tinh chỉnh kết quả."
    )

    relevant_ids: List[int] = []
    irrelevant_ids: List[int] = []
    conflict_ids: List[int] = []

    cols_per_row = 3
    for row_start in range(0, len(results), cols_per_row):
        row_items = results[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            with col:
                img_path = Path(item["image_path"])
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.warning(f"Không tìm thấy file ảnh: {img_path.name}")

                st.markdown(
                    f"**#{row_start + row_items.index(item) + 1}** | "
                    f"Nhãn: `{item['label']}` | Điểm: `{item['score']:.4f}`"
                )
                key_prefix = f"r{current_round}_img{item['image_id']}_{row_start + row_items.index(item)}"
                is_rel = st.checkbox("Relevant (Phù hợp)", key=f"rel_{key_prefix}")
                is_irrel = st.checkbox("Irrelevant (Không phù hợp)", key=f"irrel_{key_prefix}")

                if is_rel and is_irrel:
                    conflict_ids.append(int(item["image_id"]))
                elif is_rel:
                    relevant_ids.append(int(item["image_id"]))
                elif is_irrel:
                    irrelevant_ids.append(int(item["image_id"]))

    st.divider()
    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        update_clicked = st.button("Cập nhật tìm kiếm (Rocchio)", type="primary", use_container_width=True)
    with col_info:
        st.write(f"Đang chọn: **{len(relevant_ids)} Relevant**, **{len(irrelevant_ids)} Irrelevant**")

    if update_clicked:
        try:
            if conflict_ids:
                raise InvalidFeedbackError(
                    f"Các ảnh có ID {conflict_ids} đang bị tích đồng thời cả Relevant và Irrelevant (vi phạm BR04)."
                )

            q_vec: np.ndarray = st.session_state["query_vector"]
            rel_vecs = [indexer.get_vector_by_id(img_id) for img_id in relevant_ids]
            irrel_vecs = [indexer.get_vector_by_id(img_id) for img_id in irrelevant_ids]

            alpha, beta, gamma = rocchio_params
            new_query_vec = rocchio_update(
                query_vector=q_vec,
                relevant_vectors=rel_vecs,
                irrelevant_vectors=irrel_vecs,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
            new_results = indexer.search(new_query_vec, top_k=top_k)

            next_round = current_round + 1
            st.session_state["query_vector"] = new_query_vec
            st.session_state["search_results"] = new_results
            st.session_state["feedback_round"] = next_round

            # Cập nhật lịch sử mô phỏng cho tab Đánh giá
            prev = st.session_state["rounds_metrics"].get(
                current_round, {"precision": 0.60, "recall": 0.45, "map": 0.62}
            )
            st.session_state["rounds_metrics"][next_round] = {
                "precision": min(0.98, round(prev["precision"] + 0.06, 2)),
                "recall": min(0.95, round(prev["recall"] + 0.05, 2)),
                "map": min(0.98, round(prev["map"] + 0.06, 2)),
            }
            st.rerun()
        except CBIRError as exc:
            st.error(f"Lỗi [{exc.code}]: {exc.message}")


def _render_evaluation_tab() -> None:
    """Tab 2: Đánh giá hệ thống bằng Precision@K, Recall@K, mAP và biểu đồ Matplotlib."""
    st.subheader("Đánh giá hiệu năng hệ thống (Precision@K, Recall@K, mAP)")
    st.caption(
        "Khu vực này kết nối với module `evaluation/metrics.py` (Bùi Ngọc Tùng Sơn phụ trách). "
        "Hiện đang hiển thị dữ liệu mô phỏng (Mock) để kiểm chứng luồng hiển thị."
    )

    results: List[Dict[str, Any]] = st.session_state.get("search_results", [])
    retrieved_labels = [str(item.get("label", "unknown")) for item in results] or [
        "red",
        "red",
        "green",
        "blue",
        "yellow",
        "cyan",
    ]

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        query_label = st.text_input("Nhãn Ground-Truth truy vấn", value=retrieved_labels[0])
    with col_cfg2:
        eval_k = st.number_input("Giá trị K đánh giá", min_value=1, max_value=50, value=len(retrieved_labels))
    with col_cfg3:
        total_rel = st.number_input("Tổng ảnh cùng lớp trong kho", min_value=1, max_value=10000, value=6)

    try:
        p_at_k = precision_at_k(retrieved_labels, query_label, int(eval_k))
        r_at_k = recall_at_k(retrieved_labels, query_label, int(total_rel), int(eval_k))
        ap_val = average_precision(retrieved_labels, query_label)
        map_val = mean_average_precision([retrieved_labels], [query_label])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Precision@{int(eval_k)}", f"{p_at_k:.2%}")
        m2.metric(f"Recall@{int(eval_k)}", f"{r_at_k:.2%}")
        m3.metric("Average Precision (AP)", f"{ap_val:.2%}")
        m4.metric("mAP (Toàn tập)", f"{map_val:.2%}")

        st.divider()
        st.markdown("#### Biểu đồ tiến triển hiệu năng qua các vòng Relevance Feedback (Rocchio)")
        fig = evaluate_feedback_rounds(st.session_state["rounds_metrics"])
        st.pyplot(fig)

        st.markdown("#### Bảng tổng hợp các vòng đánh giá")
        table_rows = [
            {
                "Vòng phản hồi": f"Vòng {r}",
                "Precision@K": f"{vals['precision']:.2f}",
                "Recall@K": f"{vals['recall']:.2f}",
                "mAP": f"{vals['map']:.2f}",
            }
            for r, vals in sorted(st.session_state["rounds_metrics"].items())
        ]
        st.table(table_rows)
    except CBIRError as exc:
        st.error(f"Lỗi đánh giá [{exc.code}]: {exc.message}")


def main() -> None:
    """Điểm khởi chạy chính của ứng dụng Streamlit CBIR."""
    st.set_page_config(
        page_title="CBIR Đa Đặc Trưng & Relevance Feedback - Nhóm 2",
        page_icon="🔍",
        layout="wide",
    )
    _init_session_state()
    indexer = _get_indexer()

    st.title("Hệ thống Tìm kiếm Ảnh Tương tự theo Nội dung (CBIR)")
    st.markdown(
        "**Đồ án môn Đa phương tiện — Nhóm 2 (65HTTT)** | "
        "Kết hợp đa đặc trưng **(HSV + LBP + HOG)**, lập chỉ mục **FAISS** và phản hồi tương tác **Rocchio**."
    )

    weights_raw, top_k, rocchio_params = _render_sidebar(indexer)

    tab_search, tab_eval = st.tabs(
        ["Tìm kiếm & Phản hồi tương tác (Rocchio)", "Đánh giá hệ thống (Precision/Recall/mAP)"]
    )
    with tab_search:
        _render_search_tab(indexer, weights_raw, top_k, rocchio_params)
    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
