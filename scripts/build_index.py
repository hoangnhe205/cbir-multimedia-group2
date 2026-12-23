"""Script lập chỉ mục Offline cho tập dữ liệu ảnh CBIR.

Cách chạy:
    python -m scripts.build_index --dataset data/sample_images
    python -m scripts.build_index --dataset data/full_dataset/Corel-1K --mode late --index-type hnsw
    python -m scripts.build_index --dataset data/full_dataset/Corel-1K --index-type ivfpq --nlist 16 --pq-m 8
    python -m scripts.build_index --dataset data/new_images --append
"""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union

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
from core.indexing.indexer import SUPPORTED_INDEX_TYPES, FaissIndexer

logger = logging.getLogger(__name__)

_LATE_FEATURES = {
    "hsv": COLOR_DIM,
    "lbp": TEXTURE_DIM,
    "hog": SHAPE_DIM,
}


def _load_clip_extractor() -> Callable[[np.ndarray], np.ndarray]:
    """Nạp động bộ trích xuất CLIP từ `core.features.deep`."""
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
    return extractor


def _extract_clip_features(image_rgb: np.ndarray) -> np.ndarray:
    """Nạp bộ trích xuất CLIP tùy chọn chỉ khi người dùng yêu cầu chế độ CLIP."""
    extractor = _load_clip_extractor()
    vector = np.asarray(extractor(image_rgb), dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise CBIRError("Vector CLIP phải là vector 1D không rỗng và hữu hạn.")
    return vector


_DEFAULT_CLIP_EXTRACTOR = _extract_clip_features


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


def _save_or_append_index(
    vectors: List[np.ndarray],
    dimension: int,
    metadata: List[Dict[str, Any]],
    index_path: Union[str, Path],
    metadata_path: Union[str, Path],
    index_type: str,
    hnsw_m: int,
    ef_search: int,
    ef_construction: int,
    nlist: int,
    pq_m: int,
    pq_nbits: int,
    nprobe: int,
    append: bool,
) -> None:
    indexer = FaissIndexer(
        dimension=dimension,
        index_type=index_type,
        hnsw_m=hnsw_m,
        ef_search=ef_search,
        ef_construction=ef_construction,
        nlist=nlist,
        pq_m=pq_m,
        pq_nbits=pq_nbits,
        nprobe=nprobe,
    )
    matrix = (
        np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
        if vectors
        else np.empty((0, dimension), dtype=np.float32)
    )
    idx_file = Path(index_path)
    meta_file = Path(metadata_path)
    if append and idx_file.exists() and meta_file.exists():
        indexer.load_index(idx_file, meta_file)
        indexer.add_vectors(matrix, metadata)
    else:
        indexer.build_index(matrix, metadata)
    indexer.save_index(idx_file, meta_file)


def _existing_paths_and_next_id(metadata_path: Union[str, Path]) -> Tuple[set[str], int]:
    meta_file = Path(metadata_path)
    if not meta_file.exists():
        return set(), 0
    import pickle

    try:
        with meta_file.open("rb") as fh:
            existing = pickle.load(fh)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
        raise CBIRError(f"Không thể đọc metadata hiện có tại '{meta_file}': {exc}") from exc
    if not isinstance(existing, list):
        raise CBIRError("Metadata hiện có không hợp lệ.")
    seen_paths = {str(item["image_path"]).replace("\\", "/") for item in existing if isinstance(item, dict) and "image_path" in item}
    next_id = max((int(item.get("image_id", -1)) for item in existing if isinstance(item, dict)), default=-1) + 1
    return seen_paths, next_id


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
    nlist: int = 16,
    pq_m: int = 8,
    pq_nbits: int = 8,
    nprobe: int = 4,
    append: bool = False,
) -> Dict[str, Any]:
    """Quét thư mục ảnh và xây dựng (hoặc nối thêm) các chỉ mục FAISS offline."""
    if mode not in {"early", "late", "clip", "all"}:
        raise CBIRError("mode phải là 'early', 'late', 'clip' hoặc 'all'.")
    normalized_weights = validate_weights(weights)
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise CBIRError(f"Không tìm thấy thư mục dữ liệu ảnh: '{dataset_root}'.")

    wants_early = mode in {"early", "all"}
    wants_late = mode in {"late", "all"}
    wants_clip = mode in {"clip", "all"}
    # Fail-fast trước khi quét/trích xuất toàn bộ dataset nếu thiếu module CLIP thật.
    if wants_clip and _extract_clip_features is _DEFAULT_CLIP_EXTRACTOR:
        _load_clip_extractor()

    existing_paths: set[str] = set()
    next_image_id = 0
    if append:
        existing_paths, next_image_id = _existing_paths_and_next_id(metadata_path)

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
        if append and str(img_path).replace("\\", "/") in existing_paths:
            skipped += 1
            continue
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
                if clip_dimension is None:
                    clip_dimension = int(image_clip.size)
                elif image_clip.size != clip_dimension:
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
        label = (
            img_path.parent.name
            if img_path.parent != dataset_root
            else img_path.stem.split("_")[-1]
        )
        metadata.append(
            {
                "image_id": next_image_id,
                "image_path": str(img_path),
                "label": label,
            }
        )
        next_image_id += 1

    output_root = Path(index_path).parent
    output_paths: Dict[str, str] = {}
    common_kwargs = dict(
        metadata=metadata,
        metadata_path=metadata_path,
        index_type=index_type,
        hnsw_m=hnsw_m,
        ef_search=ef_search,
        ef_construction=ef_construction,
        nlist=nlist,
        pq_m=pq_m,
        pq_nbits=pq_nbits,
        nprobe=nprobe,
        append=append,
    )
    if wants_early:
        output_paths["early"] = str(index_path)
        _save_or_append_index(early_vectors, FUSED_DIM, index_path=index_path, **common_kwargs)
    if wants_late:
        for name, dimension in _LATE_FEATURES.items():
            path = output_root / f"cbir_{name}.faiss"
            output_paths[name] = str(path)
            _save_or_append_index(late_vectors[name], dimension, index_path=path, **common_kwargs)
    if wants_clip:
        if clip_dimension is None and not (append and (output_root / "cbir_clip.faiss").exists()):
            raise CBIRError("Không có vector CLIP hợp lệ để xây dựng chỉ mục.")
        if clip_dimension is not None:
            path = output_root / "cbir_clip.faiss"
            output_paths["clip"] = str(path)
            _save_or_append_index(clip_vectors, clip_dimension, index_path=path, **common_kwargs)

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
        choices=SUPPORTED_INDEX_TYPES,
        default="flat",
        help="Loại chỉ mục FAISS (flat, hnsw, ivfpq).",
    )
    parser.add_argument("--hnsw-m", type=int, default=32, help="Số kết nối tối đa cho HNSW.")
    parser.add_argument("--ef-search", type=int, default=64, help="Tham số efSearch cho HNSW.")
    parser.add_argument("--ef-construction", type=int, default=200, help="Tham số efConstruction cho HNSW.")
    parser.add_argument("--nlist", type=int, default=16, help="Số cụm Voronoi cho IVFPQ.")
    parser.add_argument("--pq-m", type=int, default=8, help="Số subquantizer cho IVFPQ.")
    parser.add_argument("--pq-nbits", type=int, default=8, help="Số bit mã hóa mỗi subquantizer cho IVFPQ.")
    parser.add_argument("--nprobe", type=int, default=4, help="Số cụm quét khi tìm kiếm IVFPQ.")
    parser.add_argument("--append", action="store_true", help="Nối thêm ảnh mới vào chỉ mục sẵn có.")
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
        nlist=args.nlist,
        pq_m=args.pq_m,
        pq_nbits=args.pq_nbits,
        nprobe=args.nprobe,
        append=args.append,
    )
    print(f"[OFFLINE INDEX] Completed: {summary}")
