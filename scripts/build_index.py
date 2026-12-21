"""Script lập chỉ mục Offline cho tập dữ liệu ảnh CBIR.

Phụ trách: Lê Duy Khánh (2351160532) - nhánh `feature/indexing-faiss`.

Cách chạy dự kiến:
    python -m scripts.build_index --dataset data/sample_images --index-out data/index/cbir.faiss --meta-out data/index/metadata.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from core.features.fusion import DEFAULT_WEIGHTS, FUSED_DIM, extract_all_features
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
from core.indexing.indexer import FaissIndexer


def build_offline_index(
    dataset_dir: Union[str, Path],
    index_path: Union[str, Path],
    metadata_path: Union[str, Path],
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> Dict[str, Any]:
    """Quét thư mục ảnh, trích xuất đa đặc trưng và xây dựng file chỉ mục FAISS offline.

    Args:
        dataset_dir: Thư mục chứa tập dữ liệu ảnh (hỗ trợ cấu trúc thư mục con theo nhãn lớp).
        index_path: Đường dẫn lưu file chỉ mục `.faiss`.
        metadata_path: Đường dẫn lưu file metadata `.pkl`.
        weights: Trọng số mặc định `(w_color, w_texture, w_shape)` khi lập chỉ mục.

    Returns:
        Dictionary thống kê quá trình lập chỉ mục:
        `{"total_indexed": int, "skipped": int, "index_path": str, "metadata_path": str}`.
    """
    # TODO: Lê Duy Khánh (2351160532) hoàn thiện logic quét đệ quy thư mục,
    # ghi nhận nhãn từ tên thư mục cha, bỏ qua ảnh lỗi có log cảnh báo,
    # gọi `indexer.build_index(...)` và `indexer.save_index(...)`.
    dataset_root = Path(dataset_dir)
    vectors: List[np.ndarray] = []
    metadata: List[Dict[str, Any]] = []
    skipped = 0

    if dataset_root.exists():
        image_files = sorted(
            p for p in dataset_root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for idx, img_path in enumerate(image_files):
            try:
                img_rgb = load_and_preprocess_image(img_path, filename=img_path.name)
                feat_vec = extract_all_features(img_rgb, weights=weights)
                vectors.append(feat_vec)
                label = img_path.parent.name if img_path.parent != dataset_root else img_path.stem.split("_")[-1]
                metadata.append(
                    {
                        "image_id": idx,
                        "image_path": str(img_path),
                        "label": label,
                    }
                )
            except Exception:
                skipped += 1

    indexer = FaissIndexer(dimension=FUSED_DIM)
    if vectors:
        matrix = np.vstack(vectors).astype(np.float32)
        indexer.build_index(matrix, metadata)
        indexer.save_index(index_path, metadata_path)

    return {
        "total_indexed": len(metadata),
        "skipped": skipped,
        "index_path": str(index_path),
        "metadata_path": str(metadata_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xây dựng chỉ mục FAISS offline cho hệ thống CBIR.")
    parser.add_argument("--dataset", type=str, default="data/sample_images", help="Thư mục chứa ảnh dữ liệu.")
    parser.add_argument("--index-out", type=str, default="data/index/cbir.faiss", help="File .faiss đầu ra.")
    parser.add_argument("--meta-out", type=str, default="data/index/metadata.pkl", help="File .pkl metadata đầu ra.")
    parser.add_argument(
        "--weights",
        type=float,
        nargs=3,
        default=list(DEFAULT_WEIGHTS),
        metavar=("W_HSV", "W_LBP", "W_HOG"),
        help="Trọng số 3 đặc trưng (HSV, LBP, HOG).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = build_offline_index(
        dataset_dir=args.dataset,
        index_path=args.index_out,
        metadata_path=args.meta_out,
        weights=(args.weights[0], args.weights[1], args.weights[2]),
    )
    print(f"[OFFLINE INDEX - SKELETON] Hoàn tất: {summary}")
