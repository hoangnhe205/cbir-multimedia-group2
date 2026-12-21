"""Tầng Giao diện (UI) Streamlit cho hệ thống CBIR đa đặc trưng kết hợp Relevance Feedback.

Đồ án môn Đa phương tiện - Nhóm 2 (65HTTT).
Phụ trách: Nguyễn Việt Hoàng (2351160522 - Trưởng nhóm) - nhánh `feature/ui-integration`.

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from core.errors import CBIRError, InvalidFeedbackError
from core.features.fusion import DEFAULT_WEIGHTS, FUSED_DIM, extract_all_features, validate_weights
from core.feedback.rocchio import rocchio_update
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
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
FULL_DATASET_DIR = PROJECT_ROOT / "data" / "full_dataset"
INDEX_FILE = PROJECT_ROOT / "data" / "index" / "cbir.faiss"
METADATA_FILE = PROJECT_ROOT / "data" / "index" / "metadata.pkl"

NFR01_SEARCH_LIMIT_MS: float = 1000.0  # NFR01: Tìm kiếm online < 1.0s
NFR01_ROCCHIO_LIMIT_MS: float = 500.0  # NFR01: Cập nhật Rocchio < 0.5s


def _format_duration(elapsed_ms: float) -> str:
    """Định dạng thời gian xử lý gọn gàng sang mili-giây (ms) hoặc giây (s)."""
    if elapsed_ms < 1000.0:
        return f"{elapsed_ms:.2f} ms"
    return f"{elapsed_ms / 1000.0:.3f} s"


def _scan_corel1k_images() -> List[Path]:
    """Quét danh sách file ảnh hợp lệ (.jpg, .jpeg, .png) trong `data/full_dataset/`."""
    if not FULL_DATASET_DIR.exists():
        return []
    return sorted(
        p
        for p in FULL_DATASET_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _count_class_images_in_dataset(label: str) -> int:
    """Đếm số ảnh cùng thư mục lớp `label` trong `data/full_dataset/` (phục vụ Recall@K)."""
    if not label or not FULL_DATASET_DIR.exists():
        return 6
    class_dir = FULL_DATASET_DIR / label
    if class_dir.is_dir():
        count = sum(
            1
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if count > 0:
            return count
    return 6


def _init_session_state() -> None:
    """Khởi tạo toàn bộ các khóa trạng thái chuẩn trong `st.session_state`."""
    defaults: Dict[str, Any] = {
        "indexer": None,
        "is_real_index": False,
        "index_status_detail": "",
        "query_image_bytes": None,
        "query_filename": None,
        "query_source_kind": None,  # "upload" | "sample" | "corel1k"
        "query_ground_truth_label": "",
        "last_uploaded_sig": None,
        "last_sample_selection": "(Không dùng ảnh mẫu)",
        "query_vector": None,
        "search_results": [],
        "feedback_round": 0,
        "last_elapsed_ms": None,
        "last_action_label": "",
        "round_history": [],
        "eval_query_label": "",
        "eval_total_relevant": 6,
        "corel1k_notice": None,
        "mock_rounds_metrics": {
            0: {"precision": 0.58, "recall": 0.42, "map": 0.60},
            1: {"precision": 0.72, "recall": 0.56, "map": 0.74},
            2: {"precision": 0.83, "recall": 0.68, "map": 0.85},
        },
        "last_weights": DEFAULT_WEIGHTS,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_or_refresh_indexer(force_reload: bool = False) -> FaissIndexer:
    """Kiểm tra file FAISS Index thật và nạp `FaissIndexer` (fallback sang 6 ảnh mẫu nếu chưa có)."""
    if st.session_state["indexer"] is None or force_reload:
        indexer = FaissIndexer(dimension=FUSED_DIM)
        has_index_files = INDEX_FILE.exists() and METADATA_FILE.exists()
        if has_index_files:
            try:
                indexer.load_index(INDEX_FILE, METADATA_FILE)
                st.session_state["is_real_index"] = True
                st.session_state["index_status_detail"] = (
                    f"Đã nạp FAISS Index thật (`cbir.faiss` & `metadata.pkl`) — "
                    f"**{indexer.get_total_images()} ảnh**."
                )
            except CBIRError as exc:
                st.session_state["is_real_index"] = False
                st.session_state["index_status_detail"] = (
                    f"Không thể nạp FAISS Index ({exc.code}). Đang chạy chế độ dự phòng "
                    f"`data/sample_images/` (**{indexer.get_total_images()} ảnh mẫu**)."
                )
        else:
            st.session_state["is_real_index"] = False
            st.session_state["index_status_detail"] = (
                f"Chưa tìm thấy `data/index/cbir.faiss` và `metadata.pkl`. "
                f"Đang chạy chế độ dự phòng `data/sample_images/` (**{indexer.get_total_images()} ảnh mẫu**)."
            )
        st.session_state["indexer"] = indexer
    return st.session_state["indexer"]


def _reset_search_session() -> None:
    """Đặt lại kết quả tìm kiếm, thời gian đo và lịch sử vòng phản hồi về trạng thái ban đầu."""
    st.session_state["query_vector"] = None
    st.session_state["search_results"] = []
    st.session_state["feedback_round"] = 0
    st.session_state["last_elapsed_ms"] = None
    st.session_state["last_action_label"] = ""
    st.session_state["round_history"] = []


def _record_round_snapshot(
    round_idx: int,
    elapsed_ms: float,
    results: List[Dict[str, Any]],
    n_relevant: int,
    n_irrelevant: int,
) -> None:
    """Ghi nhận 1 dòng lịch sử tiến triển (Vòng 0, 1, 2...) vào `st.session_state['round_history']`."""
    scores = [float(item.get("score", 0.0)) for item in results]
    avg_cosine = float(np.mean(scores)) if scores else 0.0
    retrieved_labels = [str(item.get("label", "unknown")) for item in results]

    gt_label = str(
        st.session_state.get("query_ground_truth_label")
        or st.session_state.get("eval_query_label")
        or ""
    ).strip()
    total_rel = max(1, int(st.session_state.get("eval_total_relevant", 6)))

    p_at_k: Optional[float] = None
    r_at_k: Optional[float] = None
    ap_val: Optional[float] = None

    if gt_label and retrieved_labels:
        try:
            k_val = len(retrieved_labels)
            p_at_k = precision_at_k(retrieved_labels, gt_label, k_val)
            r_at_k = recall_at_k(retrieved_labels, gt_label, total_rel, k_val)
            ap_val = average_precision(retrieved_labels, gt_label)
        except CBIRError:
            p_at_k, r_at_k, ap_val = None, None, None

    snapshot: Dict[str, Any] = {
        "round": round_idx,
        "elapsed_ms": elapsed_ms,
        "n_relevant": n_relevant,
        "n_irrelevant": n_irrelevant,
        "avg_cosine": avg_cosine,
        "precision_at_k": p_at_k,
        "recall_at_k": r_at_k,
        "ap": ap_val,
        "ground_truth_label": gt_label,
    }

    if round_idx == 0:
        st.session_state["round_history"] = [snapshot]
    else:
        history: List[Dict[str, Any]] = st.session_state.get("round_history", [])
        history = [entry for entry in history if entry["round"] != round_idx]
        history.append(snapshot)
        st.session_state["round_history"] = sorted(history, key=lambda item: item["round"])


def _render_sidebar(indexer: FaissIndexer) -> Tuple[Tuple[float, float, float], int, Tuple[float, float, float]]:
    """Hiển thị thanh bên cấu hình trọng số, Top-K, tham số Rocchio và thanh trạng thái Index."""
    st.sidebar.title("Cấu hình CBIR")
    st.sidebar.caption("Nhóm 2 - 65HTTT | Đa phương tiện")

    # Thanh trạng thái Index rõ ràng (FAISS Index thật vs Dự phòng 6 ảnh mẫu)
    st.sidebar.subheader("Trạng thái Chỉ mục (Index)")
    if st.session_state["is_real_index"]:
        st.sidebar.success(st.session_state["index_status_detail"])
    else:
        st.sidebar.warning(st.session_state["index_status_detail"])

    if st.sidebar.button("Kiểm tra / Nạp lại Index", width="stretch"):
        _load_or_refresh_indexer(force_reload=True)
        st.rerun()

    st.sidebar.divider()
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
    top_k = st.sidebar.slider(
        "Số lượng ảnh trả về (Top-K)",
        min_value=1,
        max_value=max(20, min(50, total_imgs)),
        value=default_k,
    )

    with st.sidebar.expander("3. Tham số Rocchio (BR05)", expanded=False):
        alpha = st.number_input("Alpha (Truy vấn gốc)", min_value=0.0, max_value=2.0, value=1.0, step=0.05)
        beta = st.number_input("Beta (Ảnh Relevant)", min_value=0.0, max_value=2.0, value=0.75, step=0.05)
        gamma = st.number_input("Gamma (Ảnh Irrelevant)", min_value=0.0, max_value=2.0, value=0.15, step=0.05)

    st.sidebar.divider()
    st.sidebar.markdown(f"**Tổng số ảnh trong kho:** `{indexer.get_total_images()}`")
    st.sidebar.markdown(f"**Vòng phản hồi hiện tại:** `Vòng {st.session_state['feedback_round']}`")
    if st.session_state["last_elapsed_ms"] is not None:
        st.sidebar.markdown(
            f"**Tốc độ gần nhất:** `{_format_duration(st.session_state['last_elapsed_ms'])}`"
        )

    if st.sidebar.button("Làm mới phiên tìm kiếm", width="stretch"):
        _reset_search_session()
        st.rerun()

    return weights_raw, top_k, (float(alpha), float(beta), float(gamma))


def _render_search_tab(
    indexer: FaissIndexer,
    weights_raw: Tuple[float, float, float],
    top_k: int,
    rocchio_params: Tuple[float, float, float],
) -> None:
    """Tab 1: Tải ảnh / chọn ngẫu nhiên Corel-1K, đo tốc độ tìm kiếm và phản hồi Rocchio."""
    st.subheader("Chọn ảnh truy vấn (Hỗ trợ JPG, JPEG, PNG - tối đa 10MB)")

    col_upload, col_sample, col_random = st.columns([2, 1.3, 1.3])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Tải ảnh truy vấn từ máy tính",
            type=["jpg", "jpeg", "png"],
            help="Ảnh sẽ được chuẩn hóa về RGB 256x256 trước khi trích xuất đặc trưng.",
        )

    sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.png")) if SAMPLE_IMAGES_DIR.exists() else []
    with col_sample:
        sample_names = ["(Không dùng ảnh mẫu)"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Hoặc chọn nhanh ảnh mẫu:", sample_names)

    with col_random:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        random_corel_clicked = st.button(
            "Chọn ngẫu nhiên 1 ảnh từ Corel-1K",
            width="stretch",
            help="Quét ảnh trong data/full_dataset/ và chọn ngẫu nhiên 1 ảnh kèm nhãn lớp.",
        )

    # Xử lý nút chọn ngẫu nhiên Corel-1K (ưu tiên cao nhất khi vừa bấm)
    if random_corel_clicked:
        corel_images = _scan_corel1k_images()
        if not corel_images:
            st.session_state["corel1k_notice"] = (
                "Thư mục `data/full_dataset/` hiện đang trống hoặc chưa tồn tại. "
                "Vui lòng giải nén bộ dữ liệu **Corel-1K** theo cấu trúc "
                "`data/full_dataset/<ten_lop>/*.jpg` rồi bấm lại nút này."
            )
        else:
            chosen_path = random.choice(corel_images)
            class_label = (
                chosen_path.parent.name
                if chosen_path.parent != FULL_DATASET_DIR
                else chosen_path.stem.split("_")[-1]
            )
            st.session_state["query_image_bytes"] = chosen_path.read_bytes()
            st.session_state["query_filename"] = chosen_path.name
            st.session_state["query_source_kind"] = "corel1k"
            st.session_state["query_ground_truth_label"] = class_label
            st.session_state["eval_query_label"] = class_label
            st.session_state["eval_total_relevant"] = _count_class_images_in_dataset(class_label)
            st.session_state["corel1k_notice"] = None
            _reset_search_session()
            st.rerun()

    # Xử lý upload mới (chỉ cập nhật khi người dùng thực sự chọn file mới)
    if uploaded_file is not None:
        upload_sig = (uploaded_file.name, uploaded_file.size)
        if upload_sig != st.session_state["last_uploaded_sig"]:
            st.session_state["last_uploaded_sig"] = upload_sig
            st.session_state["query_image_bytes"] = uploaded_file.getvalue()
            st.session_state["query_filename"] = uploaded_file.name
            st.session_state["query_source_kind"] = "upload"
            st.session_state["query_ground_truth_label"] = ""
            st.session_state["corel1k_notice"] = None
    else:
        st.session_state["last_uploaded_sig"] = None

    # Xử lý chọn ảnh mẫu mới (chỉ cập nhật khi dropdown thay đổi)
    if selected_sample != st.session_state["last_sample_selection"]:
        st.session_state["last_sample_selection"] = selected_sample
        if selected_sample != "(Không dùng ảnh mẫu)":
            sample_path = SAMPLE_IMAGES_DIR / selected_sample
            if sample_path.exists():
                sample_label = sample_path.stem.split("_")[-1]
                st.session_state["query_image_bytes"] = sample_path.read_bytes()
                st.session_state["query_filename"] = sample_path.name
                st.session_state["query_source_kind"] = "sample"
                st.session_state["query_ground_truth_label"] = sample_label
                st.session_state["eval_query_label"] = sample_label
                st.session_state["eval_total_relevant"] = max(1, len(sample_files))
                st.session_state["corel1k_notice"] = None

    if st.session_state.get("corel1k_notice"):
        st.info(st.session_state["corel1k_notice"])

    # Khu vực xem trước ảnh truy vấn & nút tìm kiếm Vòng 0
    if st.session_state["query_image_bytes"] is not None:
        col_preview, col_action = st.columns([1, 2])
        gt_label = st.session_state.get("query_ground_truth_label", "")
        source_kind = st.session_state.get("query_source_kind", "")

        caption_text = f"Ảnh truy vấn: {st.session_state['query_filename']}"
        if gt_label:
            caption_text += f" | Nhãn lớp: {gt_label}"

        with col_preview:
            st.image(
                st.session_state["query_image_bytes"],
                caption=caption_text,
                width=220,
            )
        with col_action:
            if source_kind == "corel1k" and gt_label:
                st.success(
                    f"Nguồn ảnh: **Corel-1K** (`data/full_dataset/{gt_label}/{st.session_state['query_filename']}`) — "
                    f"Đã tự động điền nhãn Ground-Truth **`{gt_label}`** sang tab Đánh giá."
                )
            elif source_kind == "sample" and gt_label:
                st.info(
                    f"Nguồn ảnh: **Ảnh mẫu** (`data/sample_images/{st.session_state['query_filename']}`) — "
                    f"Nhãn lớp: **`{gt_label}`**."
                )
            else:
                st.markdown(
                    "Nhấn nút bên dưới để trích xuất đa đặc trưng **(HSV + LBP + HOG)** "
                    "và truy vấn Top-K trên FAISS."
                )

            if st.button("Tìm kiếm ảnh tương tự (Vòng 0)", type="primary"):
                try:
                    t_start = time.perf_counter()
                    img_rgb = load_and_preprocess_image(
                        st.session_state["query_image_bytes"],
                        filename=st.session_state["query_filename"],
                    )
                    query_vec = extract_all_features(img_rgb, weights=weights_raw)
                    results = indexer.search(query_vec, top_k=top_k)
                    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                    st.session_state["query_vector"] = query_vec
                    st.session_state["search_results"] = results
                    st.session_state["feedback_round"] = 0
                    st.session_state["last_weights"] = weights_raw
                    st.session_state["last_elapsed_ms"] = elapsed_ms
                    st.session_state["last_action_label"] = "Tìm kiếm ban đầu (Vòng 0)"

                    _record_round_snapshot(
                        round_idx=0,
                        elapsed_ms=elapsed_ms,
                        results=results,
                        n_relevant=0,
                        n_irrelevant=0,
                    )
                    st.success(
                        f"Tìm thấy {len(results)} ảnh tương tự trong **{_format_duration(elapsed_ms)}** (Vòng 0)."
                    )
                except CBIRError as exc:
                    st.error(f"Lỗi [{exc.code}]: {exc.message}")
    else:
        st.info(
            "Vui lòng tải lên một ảnh JPG/PNG, chọn ảnh mẫu, hoặc nhấn "
            "**Chọn ngẫu nhiên 1 ảnh từ Corel-1K** để bắt đầu tìm kiếm."
        )

    st.divider()

    # Hiển thị đồng hồ đo tốc độ (NFR01) & lưới ảnh kết quả
    results: List[Dict[str, Any]] = st.session_state.get("search_results", [])
    if not results:
        st.caption("Chưa có kết quả tìm kiếm. Hãy chọn ảnh truy vấn và nhấn 'Tìm kiếm ảnh tương tự (Vòng 0)'.")
        return

    current_round = st.session_state["feedback_round"]
    elapsed_ms = st.session_state.get("last_elapsed_ms")
    avg_score = float(np.mean([float(item.get("score", 0.0)) for item in results]))

    st.subheader(f"Kết quả tìm kiếm Top-{len(results)} (Vòng phản hồi: {current_round})")

    # Thanh chỉ số hiệu năng & tốc độ ngay phía trên lưới kết quả (chứng minh NFR01 < 1.0s)
    m_round, m_speed, m_cosine, m_count = st.columns(4)
    m_round.metric("Vòng hiện tại", f"Vòng {current_round}")
    if elapsed_ms is not None:
        limit_ms = NFR01_SEARCH_LIMIT_MS if current_round == 0 else NFR01_ROCCHIO_LIMIT_MS
        nfr_badge = (
            f"Đạt NFR01 (< {limit_ms / 1000.0:.1f}s)"
            if elapsed_ms < limit_ms
            else f"Vượt NFR01 (>= {limit_ms / 1000.0:.1f}s)"
        )
        m_speed.metric(
            label="Thời gian xử lý",
            value=_format_duration(elapsed_ms),
            delta=nfr_badge,
            delta_color="normal" if elapsed_ms < limit_ms else "inverse",
        )
    else:
        m_speed.metric("Thời gian xử lý", "—")
    m_cosine.metric("Cosine TB (Top-K)", f"{avg_score:.4f}")
    m_count.metric("Số ảnh trả về", f"{len(results)}")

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
        for offset, (col, item) in enumerate(zip(cols, row_items)):
            rank = row_start + offset + 1
            with col:
                img_path = Path(item["image_path"])
                if img_path.exists():
                    st.image(str(img_path), width="stretch")
                else:
                    st.warning(f"Không tìm thấy file ảnh: {img_path.name}")

                st.markdown(
                    f"**#{rank}** | Nhãn: `{item['label']}` | Điểm: `{float(item['score']):.4f}`"
                )
                key_prefix = f"r{current_round}_img{item['image_id']}_{rank}"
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
        update_clicked = st.button("Cập nhật tìm kiếm (Rocchio)", type="primary", width="stretch")
    with col_info:
        st.write(f"Đang chọn: **{len(relevant_ids)} Relevant**, **{len(irrelevant_ids)} Irrelevant**")

    if update_clicked:
        try:
            if conflict_ids:
                raise InvalidFeedbackError(
                    f"Các ảnh có ID {conflict_ids} đang bị tích đồng thời cả Relevant và Irrelevant (vi phạm BR04)."
                )

            q_vec: np.ndarray = st.session_state["query_vector"]
            alpha, beta, gamma = rocchio_params

            t_start = time.perf_counter()
            rel_vecs = [indexer.get_vector_by_id(img_id) for img_id in relevant_ids]
            irrel_vecs = [indexer.get_vector_by_id(img_id) for img_id in irrelevant_ids]

            new_query_vec = rocchio_update(
                query_vector=q_vec,
                relevant_vectors=rel_vecs,
                irrelevant_vectors=irrel_vecs,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
            new_results = indexer.search(new_query_vec, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            next_round = current_round + 1
            st.session_state["query_vector"] = new_query_vec
            st.session_state["search_results"] = new_results
            st.session_state["feedback_round"] = next_round
            st.session_state["last_elapsed_ms"] = elapsed_ms
            st.session_state["last_action_label"] = f"Cập nhật Rocchio (Vòng {next_round})"

            _record_round_snapshot(
                round_idx=next_round,
                elapsed_ms=elapsed_ms,
                results=new_results,
                n_relevant=len(relevant_ids),
                n_irrelevant=len(irrelevant_ids),
            )
            st.rerun()
        except CBIRError as exc:
            st.error(f"Lỗi [{exc.code}]: {exc.message}")


def _render_evaluation_tab() -> None:
    """Tab 2: Đánh giá Precision@K, Recall@K, AP, mAP, bảng tiến triển Rocchio và biểu đồ Matplotlib."""
    st.subheader("Đánh giá hiệu năng hệ thống (Precision@K, Recall@K, AP, mAP)")
    st.caption(
        "Kết nối trực tiếp với module `evaluation/metrics.py` và dữ liệu lịch sử từng vòng phản hồi "
        "lưu trong `st.session_state`."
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

    if not st.session_state.get("eval_query_label"):
        st.session_state["eval_query_label"] = retrieved_labels[0]

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        query_label = st.text_input("Nhãn Ground-Truth truy vấn", key="eval_query_label")
    with col_cfg2:
        eval_k = st.number_input(
            "Giá trị K đánh giá",
            min_value=1,
            max_value=max(50, len(retrieved_labels)),
            value=len(retrieved_labels),
        )
    with col_cfg3:
        total_rel = st.number_input(
            "Tổng ảnh cùng lớp trong kho",
            min_value=1,
            max_value=10000,
            key="eval_total_relevant",
        )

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
        st.markdown("#### Bảng theo dõi tiến triển các vòng Rocchio (Vòng 0 → Vòng N)")
        round_history: List[Dict[str, Any]] = st.session_state.get("round_history", [])

        if round_history:
            table_rows: List[Dict[str, Any]] = []
            for entry in round_history:
                r_idx = int(entry["round"])
                ms = float(entry["elapsed_ms"])
                limit_ms = NFR01_SEARCH_LIMIT_MS if r_idx == 0 else NFR01_ROCCHIO_LIMIT_MS
                table_rows.append(
                    {
                        "Vòng": f"Vòng {r_idx}",
                        "Thời gian xử lý": _format_duration(ms),
                        "NFR01": "Đạt" if ms < limit_ms else "Chưa đạt",
                        "Relevant đã chọn": int(entry["n_relevant"]),
                        "Irrelevant đã chọn": int(entry["n_irrelevant"]),
                        "Cosine TB (Top-K)": round(float(entry["avg_cosine"]), 4),
                        "Precision@K": (
                            f"{entry['precision_at_k']:.2%}"
                            if entry["precision_at_k"] is not None
                            else "—"
                        ),
                        "Recall@K": (
                            f"{entry['recall_at_k']:.2%}"
                            if entry["recall_at_k"] is not None
                            else "—"
                        ),
                        "AP": f"{entry['ap']:.2%}" if entry["ap"] is not None else "—",
                    }
                )
            st.dataframe(table_rows, width="stretch", hide_index=True)
        else:
            st.info(
                "Chưa có lịch sử tìm kiếm trong phiên hiện tại. Hãy chạy **Tìm kiếm ảnh tương tự (Vòng 0)** "
                "và thử nhấn **Cập nhật tìm kiếm (Rocchio)** ở tab 1 để ghi nhận tiến triển qua từng vòng."
            )

        st.divider()
        st.markdown("#### Biểu đồ tiến triển hiệu năng qua các vòng Relevance Feedback (Rocchio)")

        chart_rounds_metrics: Dict[int, Dict[str, float]] = {}
        for entry in round_history:
            if (
                entry.get("precision_at_k") is not None
                and entry.get("recall_at_k") is not None
                and entry.get("ap") is not None
            ):
                chart_rounds_metrics[int(entry["round"])] = {
                    "precision": float(entry["precision_at_k"]),
                    "recall": float(entry["recall_at_k"]),
                    "map": float(entry["ap"]),
                }

        if not chart_rounds_metrics:
            st.caption("Đang hiển thị biểu đồ với dữ liệu mô phỏng mặc định (chưa có vòng đánh giá có nhãn Ground-Truth).")
            chart_rounds_metrics = st.session_state["mock_rounds_metrics"]

        fig = evaluate_feedback_rounds(chart_rounds_metrics)
        st.pyplot(fig)
        plt.close(fig)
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
    indexer = _load_or_refresh_indexer()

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
