"""Script lập chỉ mục Offline cho tập dữ liệu ảnh CBIR.

Cách chạy dự kiến:
    python -m scripts.build_index --dataset data/sample_images
    python -m scripts.build_index --dataset data/sample_images --mode late --index-type hnsw
"""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from core.errors import CBIRError
from core.features.color import COLOR_DIM, extract_hsv_histogram
from core.features.fusion import (
    DEFAULT_WEIGHTS,
    FUSED_DIM,
    extract_all_features,
    fuse_features,
    validate_weights,
)
from core.features.shape import SHAPE_DIM, extract_hog_features
from core.features.texture import TEXTURE_DIM, extract_lbp_features
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
from core.indexing.indexer import FaissIndexer

logger = logging.getLogger(__name__)

_LATE_FEATURES = {
    "hsv": COLOR_DIM,
    "lbp": TEXTURE_DIM,
    "hog": SHAPE_DIM,
}


def _extract_clip_features(image_rgb: np.ndarray) -> np.ndarray:
    """Nạp bộ trích xuất CLIP tùy chọn chỉ khi người dùng yêu cầu chế độ CLIP."""
    try:
        deep_module = importlib.import_module("core.features.deep")
    except ImportError as exc:
        raise CBIRError(
            "Không thể nạp core.features.deep để trích xuất CLIP. "
            "Hãy thêm module deep.py và cài requirements-dl.txt."
        ) from exc

    extractor = getattr(deep_module, "extract_clip_features", None)
    if not callable(extractor):
        raise CBIRError(
            "core.features.deep phải cung cấp hàm extract_clip_features(image_rgb)."
        )
    vector = np.asarray(extractor(image_rgb), dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise CBIRError("Vector CLIP phải là vector 1D không rỗng và hữu hạn.")
    return vector


def _validated_feature(
    vector: np.ndarray,
    dimension: int,
    feature_name: str,
) -> np.ndarray:
    if (
        not isinstance(vector, np.ndarray)
        or vector.shape != (dimension,)
        or vector.dtype != np.float32
        or not np.isfinite(vector).all()
    ):
        raise CBIRError(
            f"Đặc trưng {feature_name} phải có shape ({dimension},), dtype float32 "
            "và chứa giá trị hữu hạn."
        )
    return vector


def _save_index(
    vectors: List[np.ndarray],
    dimension: int,
    metadata: List[Dict[str, Any]],
    index_path: Union[str, Path],
    metadata_path: Union[str, Path],
    index_type: str,
    hnsw_m: int,
    ef_search: int,
    ef_construction: int,
) -> None:
    indexer = FaissIndexer(
        dimension=dimension,
        index_type=index_type,
        hnsw_m=hnsw_m,
        ef_search=ef_search,
        ef_construction=ef_construction,
    )
    matrix = (
        np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
        if vectors
        else np.empty((0, dimension), dtype=np.float32)
    )
    indexer.build_index(matrix, metadata)
    indexer.save_index(index_path, metadata_path)


def build_offline_index(
    dataset_dir: Union[str, Path],
    index_path: Union[str, Path],
    metadata_path: Union[str, Path],
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    mode: str = "early",
    index_type: str = "flat",
    hnsw_m: int = 32,
    ef_search: int = 64,
    ef_construction: int = 200,
) -> Dict[str, Any]:
    """Quét thư mục ảnh và xây dựng một hoặc nhiều chỉ mục FAISS offline.

    `mode="early"` giữ hành vi cũ; `late`, `clip` và `all` lần lượt xây dựng
    các chỉ mục riêng HSV/LBP/HOG, CLIP hoặc toàn bộ các loại chỉ mục.
    """
    if mode not in {"early", "late", "clip", "all"}:
        raise CBIRError("mode phải là 'early', 'late', 'clip' hoặc 'all'.")
    normalized_weights = validate_weights(weights)
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise CBIRError(f"Không tìm thấy thư mục dữ liệu ảnh: '{dataset_root}'.")

    wants_early = mode in {"early", "all"}
    wants_late = mode in {"late", "all"}
    wants_clip = mode in {"clip", "all"}
    early_vectors: List[np.ndarray] = []
    late_vectors: Dict[str, List[np.ndarray]] = {name: [] for name in _LATE_FEATURES}
    clip_vectors: List[np.ndarray] = []
    clip_dimension: int | None = None
    metadata: List[Dict[str, Any]] = []
    skipped = 0

    image_files = sorted(
        p for p in dataset_root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for img_path in image_files:
        image_early: np.ndarray | None = None
        image_features: Dict[str, np.ndarray] = {}
        image_clip: np.ndarray | None = None
        try:
            img_rgb = load_and_preprocess_image(img_path, filename=img_path.name)
            if wants_late:
                extractors = {
                    "hsv": extract_hsv_histogram,
                    "lbp": extract_lbp_features,
                    "hog": extract_hog_features,
                }
                image_features = {
                    name: _validated_feature(
                        extractors[name](img_rgb),
                        dimension,
                        name.upper(),
                    )
                    for name, dimension in _LATE_FEATURES.items()
                }
                if wants_early:
                    image_early = fuse_features(
                        image_features["hsv"],
                        image_features["lbp"],
                        image_features["hog"],
                        weights=normalized_weights,
                    )
            elif wants_early:
                feat_vec = extract_all_features(img_rgb, weights=normalized_weights)
                image_early = _validated_feature(feat_vec, FUSED_DIM, "fused")

            if wants_clip:
                image_clip = _extract_clip_features(img_rgb)
                clip_vector = image_clip
                if clip_dimension is None:
                    clip_dimension = int(clip_vector.size)
                elif clip_vector.size != clip_dimension:
                    raise CBIRError(
                        "Số chiều vector CLIP không đồng nhất giữa các ảnh trong tập dữ liệu."
                    )
        except CBIRError as exc:
            skipped += 1
            logger.warning("Bỏ qua ảnh '%s': %s", img_path, exc)
            continue

        if image_early is not None:
            early_vectors.append(image_early)
        for name, vector in image_features.items():
            late_vectors[name].append(vector)
        if image_clip is not None:
            clip_vectors.append(image_clip)
        image_id = len(metadata)
        label = (
            img_path.parent.name
            if img_path.parent != dataset_root
            else img_path.stem.split("_")[-1]
        )
        metadata.append(
            {
                "image_id": image_id,
                "image_path": str(img_path),
                "label": label,
            }
        )

    output_root = Path(index_path).parent
    output_paths: Dict[str, str] = {}
    if wants_early:
        output_paths["early"] = str(index_path)
        _save_index(
            early_vectors,
            FUSED_DIM,
            metadata,
            index_path,
            metadata_path,
            index_type,
            hnsw_m,
            ef_search,
            ef_construction,
        )
    if wants_late:
        for name in _LATE_FEATURES:
            dimension = _LATE_FEATURES[name]
            path = output_root / f"cbir_{name}.faiss"
            output_paths[name] = str(path)
            _save_index(
                late_vectors[name],
                dimension,
                metadata,
                path,
                metadata_path,
                index_type,
                hnsw_m,
                ef_search,
                ef_construction,
            )
    if wants_clip:
        if clip_dimension is None:
            raise CBIRError("Không có vector CLIP hợp lệ để xây dựng chỉ mục.")
        path = output_root / "cbir_clip.faiss"
        output_paths["clip"] = str(path)
        _save_index(
            clip_vectors,
            clip_dimension,
            metadata,
            path,
            metadata_path,
            index_type,
            hnsw_m,
            ef_search,
            ef_construction,
        )

    return {
        "total_indexed": len(metadata),
        "skipped": skipped,
        "index_path": next(iter(output_paths.values()), str(index_path)),
        "index_paths": output_paths,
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
    parser.add_argument(
        "--mode",
        choices=("early", "late", "clip", "all"),
        default="early",
        help="early: vector hợp nhất; late: HSV/LBP/HOG riêng; clip: embedding CLIP; all: tất cả.",
    )
    parser.add_argument(
        "--index-type",
        choices=("flat", "hnsw"),
        default="flat",
        help="Loại chỉ mục FAISS.",
    )
    parser.add_argument("--hnsw-m", type=int, default=32, help="Số kết nối tối đa cho HNSW.")
    parser.add_argument("--ef-search", type=int, default=64, help="Tham số efSearch cho HNSW.")
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=200,
        help="Tham số efConstruction cho HNSW.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = build_offline_index(
        dataset_dir=args.dataset,
        index_path=args.index_out,
        metadata_path=args.meta_out,
        weights=(args.weights[0], args.weights[1], args.weights[2]),
        mode=args.mode,
        index_type=args.index_type,
        hnsw_m=args.hnsw_m,
        ef_search=args.ef_search,
        ef_construction=args.ef_construction,
    )
    print(f"[OFFLINE INDEX] Completed: {summary}")
