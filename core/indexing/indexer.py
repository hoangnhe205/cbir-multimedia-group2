"""Module lập chỉ mục và tìm kiếm ảnh tương tự sử dụng FAISS.

Phụ trách: Lê Duy Khánh (2351160532) - nhánh `feature/indexing-faiss`.
"""

from __future__ import annotations

import importlib
import pickle
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from core.errors import CBIRError, IndexDimensionMismatchError, IndexNotFoundError
from core.features.fusion import FUSED_DIM, validate_weights


def _load_faiss() -> Any:
    """Nạp FAISS khi cần để UI vẫn mở được nếu chưa cài dependency hoặc chưa có index."""
    try:
        return importlib.import_module("faiss")
    except ImportError as exc:
        raise CBIRError(
            "Không thể nạp thư viện FAISS. Hãy cài đặt requirements.txt và kiểm tra môi trường Python."
        ) from exc


def _normalize_metadata(metadata: Any, expected_count: int) -> List[Dict[str, Any]]:
    if not isinstance(metadata, list) or len(metadata) != expected_count:
        raise CBIRError(
            "Metadata không hợp lệ hoặc số phần tử không khớp với số vector trong chỉ mục."
        )

    normalized: List[Dict[str, Any]] = []
    seen_ids = set()
    for row, item in enumerate(metadata):
        if not isinstance(item, dict) or "image_path" not in item or "label" not in item:
            raise CBIRError(f"Metadata tại vị trí {row} phải có image_path và label.")
        normalized_item = dict(item)
        try:
            image_id = int(normalized_item.get("image_id", row))
        except (TypeError, ValueError) as exc:
            raise CBIRError(f"image_id không hợp lệ tại metadata vị trí {row}.") from exc
        if image_id in seen_ids:
            raise CBIRError(f"image_id bị trùng trong metadata: {image_id}.")
        normalized_item["image_id"] = image_id
        normalized_item["image_path"] = str(normalized_item["image_path"])
        normalized_item["label"] = str(normalized_item["label"])
        normalized.append(normalized_item)
        seen_ids.add(image_id)
    return normalized


class FaissIndexer:
    """Quản lý chỉ mục vector FAISS (Flat/HNSW, Cosine Similarity) và metadata ảnh.

    Attributes:
        dimension: Số chiều vector (mặc định FUSED_DIM; tự nhận diện khi build/load).
        metadata: Danh sách thông tin ảnh ánh xạ theo chỉ số FAISS (`image_id`).
    """

    def __init__(
        self,
        dimension: int | None = None,
        index_type: str = "flat",
        hnsw_m: int = 32,
        ef_search: int = 64,
        ef_construction: int = 200,
    ) -> None:
        """Khởi tạo đối tượng FaissIndexer.

        Args:
            dimension: Số chiều vector. Mặc định giữ `FUSED_DIM` khi build, nhưng
                tự nhận diện số chiều khi load chỉ mục đã có.
            index_type: Loại chỉ mục, hỗ trợ `flat` hoặc `hnsw`.
            hnsw_m: Số kết nối tối đa mỗi node của HNSW.
            ef_search: Kích thước tập ứng viên tìm kiếm của HNSW.
            ef_construction: Kích thước tập ứng viên khi xây dựng HNSW.
        """
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension phải là số nguyên dương.")
        if not isinstance(index_type, str) or index_type.lower() not in {"flat", "hnsw"}:
            raise ValueError("index_type phải là 'flat' hoặc 'hnsw'.")
        for name, value in (
            ("hnsw_m", hnsw_m),
            ("ef_search", ef_search),
            ("ef_construction", ef_construction),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} phải là số nguyên dương.")

        self._dimension_explicit = dimension is not None
        self.dim: int = FUSED_DIM if dimension is None else dimension
        self.dimension: int = self.dim
        self.index_type = index_type.lower()
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search
        self.ef_construction = ef_construction
        self.index: Any = None
        self.metadata: List[Dict[str, Any]] = []

    def build_index(
        self,
        vectors: np.ndarray,
        metadata: List[Dict[str, Any]],
    ) -> None:
        """Xây dựng chỉ mục FAISS từ ma trận vector đặc trưng và danh sách metadata.

        Args:
            vectors: Ma trận 2D `np.ndarray` (`np.float32`), shape `(N, dimension)`.
            metadata: Danh sách `N` phần tử dict gồm `{"image_path": str, "label": str}`.

        Raises:
            IndexDimensionMismatchError: Nếu số cột của `vectors` khác `self.dimension`.
        """
        if vectors.ndim != 2:
            raise IndexDimensionMismatchError(
                f"Kỳ vọng ma trận vector (N, {self.dimension}), nhận được {vectors.shape}."
            )
        dimension = int(vectors.shape[1])
        if dimension <= 0 or (self._dimension_explicit and dimension != self.dimension):
            raise IndexDimensionMismatchError(
                f"Kỳ vọng ma trận vector (N, {self.dimension}), nhận được {vectors.shape}."
            )
        if len(metadata) != vectors.shape[0]:
            raise CBIRError(
                f"Số metadata ({len(metadata)}) không khớp số vector ({vectors.shape[0]})."
            )
        matrix = np.array(vectors, dtype=np.float64, order="C", copy=True)
        if not np.isfinite(matrix).all():
            raise CBIRError("Ma trận vector chứa giá trị NaN hoặc vô cực.")

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all():
            raise CBIRError("Không thể chuẩn hóa ma trận vector do giá trị quá lớn.")
        np.divide(matrix, norms, out=matrix, where=norms > 0)
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise CBIRError("Ma trận vector không thể biểu diễn dưới dạng float32.")
        normalized_metadata = _normalize_metadata(metadata, matrix.shape[0])

        faiss = _load_faiss()
        if self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(
                dimension,
                self.hnsw_m,
                faiss.METRIC_INNER_PRODUCT,
            )
            index.hnsw.efConstruction = self.ef_construction
            index.hnsw.efSearch = self.ef_search
        else:
            index = faiss.IndexFlatIP(dimension)
        if matrix.shape[0]:
            index.add(matrix)
        self.dim = dimension
        self.dimension = dimension
        self.index = index
        self.metadata = normalized_metadata

    def save_index(
        self,
        index_path: Union[str, Path],
        metadata_path: Union[str, Path],
    ) -> None:
        """Lưu chỉ mục FAISS (`.faiss`) và metadata (`.pkl`) xuống đĩa.

        Args:
            index_path: Đường dẫn lưu file `.faiss`.
            metadata_path: Đường dẫn lưu file `.pkl`.
        """
        if self.index is None:
            raise CBIRError("Chưa có chỉ mục để lưu. Hãy gọi build_index() hoặc load_index() trước.")

        index_file = Path(index_path)
        meta_file = Path(metadata_path)
        try:
            index_file.parent.mkdir(parents=True, exist_ok=True)
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            faiss = _load_faiss()
            faiss.write_index(self.index, str(index_file))
            with meta_file.open("wb") as metadata_file:
                pickle.dump(self.metadata, metadata_file, protocol=pickle.HIGHEST_PROTOCOL)
        except (OSError, RuntimeError, pickle.PicklingError) as exc:
            raise CBIRError(
                f"Không thể lưu chỉ mục hoặc metadata: {exc}",
                details={"index_path": str(index_file), "metadata_path": str(meta_file)},
            ) from exc

    def load_index(
        self,
        index_path: Union[str, Path],
        metadata_path: Union[str, Path],
    ) -> None:
        """Nạp chỉ mục FAISS (`.faiss`) và metadata (`.pkl`) từ đĩa vào bộ nhớ.

        Args:
            index_path: Đường dẫn tới file `.faiss`.
            metadata_path: Đường dẫn tới file `.pkl`.

        Raises:
            IndexNotFoundError: Nếu file chỉ mục hoặc metadata không tồn tại.
            IndexDimensionMismatchError: Nếu dimension được cấu hình tường minh không khớp.
        """
        idx_file = Path(index_path)
        meta_file = Path(metadata_path)
        if not idx_file.exists() or not meta_file.exists():
            raise IndexNotFoundError(
                f"Không tìm thấy chỉ mục tại '{idx_file}' hoặc metadata tại '{meta_file}'."
            )
        try:
            faiss = _load_faiss()
            index = faiss.read_index(str(idx_file))
            with meta_file.open("rb") as metadata_file:
                metadata = pickle.load(metadata_file)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            raise CBIRError(
                f"Không thể đọc chỉ mục hoặc metadata: {exc}",
                details={"index_path": str(idx_file), "metadata_path": str(meta_file)},
            ) from exc

        if self._dimension_explicit and index.d != self.dimension:
            raise IndexDimensionMismatchError(
                f"Chỉ mục có {index.d} chiều, không khớp cấu hình ({self.dimension} chiều)."
            )
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise CBIRError("Chỉ mục FAISS phải sử dụng Inner Product để tính Cosine Similarity.")
        normalized_metadata = _normalize_metadata(metadata, index.ntotal)

        self.dim = int(index.d)
        self.dimension = self.dim
        self.index = index
        self.metadata = normalized_metadata

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm Top-K ảnh tương tự nhất với vector truy vấn.

        Args:
            query_vector: Vector truy vấn 1D `np.float32`, shape `(dimension,)`, đã chuẩn hóa L2.
            top_k: Số lượng kết quả cần trả về (1 <= top_k <= số ảnh trong chỉ mục).

        Returns:
            Danh sách các dict sắp xếp giảm dần theo độ tương đồng:
            `[{"image_id": int, "image_path": str, "label": str, "score": float}, ...]`.

        Raises:
            IndexDimensionMismatchError: Nếu số chiều `query_vector` khác `self.dimension`.
        """
        if self.index is None:
            raise IndexNotFoundError(
                "Chưa có chỉ mục để tìm kiếm. Hãy gọi build_index() hoặc load_index() trước."
            )

        q_vec = np.asarray(query_vector, dtype=np.float64)
        if q_vec.ndim != 1 or q_vec.shape[0] != self.dimension:
            raise IndexDimensionMismatchError(
                f"Vector truy vấn phải có shape ({self.dimension},), nhận được {q_vec.shape}."
            )
        if not np.isfinite(q_vec).all():
            raise CBIRError("Vector truy vấn chứa giá trị NaN hoặc vô cực.")
        if (
            not isinstance(top_k, (int, np.integer))
            or isinstance(top_k, (bool, np.bool_))
            or top_k <= 0
        ):
            raise CBIRError("top_k phải là số nguyên dương.")
        q_norm = float(np.linalg.norm(q_vec))
        if not np.isfinite(q_norm):
            raise CBIRError("Không thể chuẩn hóa vector truy vấn do giá trị quá lớn.")
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        if not self.metadata or self.index.ntotal == 0:
            return []

        k = min(int(top_k), int(self.index.ntotal))
        scores, indices = self.index.search(
            np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32),
            k,
        )
        results: List[Dict[str, Any]] = []
        for score, row in zip(scores[0], indices[0]):
            if row < 0:
                continue
            item = self.metadata[int(row)]
            results.append(
                {
                    "image_id": int(item["image_id"]),
                    "image_path": str(item["image_path"]),
                    "label": str(item["label"]),
                    "score": float(np.clip(score, -1.0, 1.0)),
                }
            )
        return results

    def get_vector_by_id(self, image_id: int) -> np.ndarray:
        """Lấy lại vector đặc trưng của một ảnh theo `image_id` để phục vụ phản hồi Rocchio.

        Args:
            image_id: Chỉ số định danh của ảnh trong chỉ mục FAISS.

        Returns:
            Vector 1D `np.ndarray` (`np.float32`), shape `(dimension,)`, đã chuẩn hóa L2.
        """
        if self.index is None:
            raise IndexNotFoundError("Chưa có chỉ mục để khôi phục vector.")

        for row, item in enumerate(self.metadata):
            if int(item["image_id"]) == int(image_id):
                return np.asarray(self.index.reconstruct(row), dtype=np.float32)
        raise IndexNotFoundError(f"Không tìm thấy image_id={image_id} trong chỉ mục.")

    def get_total_images(self) -> int:
        """Trả về tổng số ảnh hiện có trong chỉ mục."""
        if self.index is not None:
            return int(self.index.ntotal)
        return 0


class MultiIndexLateFusion:
    """Nạp các chỉ mục HSV, LBP, HOG và tổng hợp điểm theo trọng số tại thời gian chạy."""

    def __init__(self) -> None:
        self.indexers: Dict[str, FaissIndexer] = {}
        self.metadata: List[Dict[str, Any]] = []

    def load_indices(
        self,
        hsv_index_path: Union[str, Path],
        lbp_index_path: Union[str, Path],
        hog_index_path: Union[str, Path],
        metadata_path: Union[str, Path],
    ) -> None:
        """Nạp ba chỉ mục riêng dùng chung một file metadata."""
        paths = {
            "hsv": hsv_index_path,
            "lbp": lbp_index_path,
            "hog": hog_index_path,
        }
        loaded: Dict[str, FaissIndexer] = {}
        for name, index_path in paths.items():
            indexer = FaissIndexer()
            indexer.load_index(index_path, metadata_path)
            loaded[name] = indexer

        reference = loaded["hsv"].metadata
        reference_rows = [
            (item["image_id"], item["image_path"], item["label"]) for item in reference
        ]
        for name in ("lbp", "hog"):
            candidate_rows = [
                (item["image_id"], item["image_path"], item["label"])
                for item in loaded[name].metadata
            ]
            if candidate_rows != reference_rows:
                raise CBIRError(f"Metadata của chỉ mục {name.upper()} không đồng bộ với HSV.")

        self.indexers = loaded
        self.metadata = reference

    def search_late_fusion(
        self,
        query_hsv: np.ndarray,
        query_lbp: np.ndarray,
        query_hog: np.ndarray,
        weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Tính cosine similarity cho từng nhánh rồi hợp nhất chính xác theo trọng số."""
        if not self.indexers:
            raise IndexNotFoundError("Hãy gọi load_indices() trước khi tìm kiếm late fusion.")
        if (
            not isinstance(top_k, (int, np.integer))
            or isinstance(top_k, (bool, np.bool_))
            or top_k <= 0
        ):
            raise CBIRError("top_k phải là số nguyên dương.")
        normalized_weights = validate_weights(weights)
        queries = {
            "hsv": query_hsv,
            "lbp": query_lbp,
            "hog": query_hog,
        }

        combined_scores = np.zeros(len(self.metadata), dtype=np.float64)
        for position, name in enumerate(("hsv", "lbp", "hog")):
            indexer = self.indexers[name]
            query = np.asarray(queries[name], dtype=np.float64)
            if query.ndim != 1 or query.shape[0] != indexer.dimension:
                raise IndexDimensionMismatchError(
                    f"Vector truy vấn {name.upper()} phải có shape ({indexer.dimension},), "
                    f"nhận được {query.shape}."
                )
            if not np.isfinite(query).all():
                raise CBIRError(f"Vector truy vấn {name.upper()} chứa NaN hoặc vô cực.")
            query_norm = float(np.linalg.norm(query))
            if not np.isfinite(query_norm):
                raise CBIRError(f"Không thể chuẩn hóa vector truy vấn {name.upper()}.")
            if query_norm > 0:
                query = query / query_norm

            index = indexer.index
            if index is None:
                raise IndexNotFoundError(f"Chỉ mục {name.upper()} chưa được nạp.")
            if index.ntotal != len(self.metadata):
                raise CBIRError(f"Số vector trong chỉ mục {name.upper()} không khớp metadata.")
            if index.ntotal == 0:
                continue

            vectors = np.asarray(index.reconstruct_n(0, int(index.ntotal)), dtype=np.float64)
            if vectors.shape != (len(self.metadata), indexer.dimension):
                raise CBIRError(f"Không thể khôi phục vector từ chỉ mục {name.upper()}.")
            if not np.isfinite(vectors).all():
                raise CBIRError(f"Chỉ mục {name.upper()} chứa vector NaN hoặc vô cực.")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            np.divide(vectors, norms, out=vectors, where=norms > 0)
            combined_scores += normalized_weights[position] * (vectors @ query)

        if not self.metadata:
            return []
        order = np.lexsort(
            (
                np.asarray([item["image_id"] for item in self.metadata]),
                -combined_scores,
            )
        )
        results: List[Dict[str, Any]] = []
        for row in order[: min(int(top_k), len(self.metadata))]:
            item = self.metadata[int(row)]
            results.append(
                {
                    "image_id": int(item["image_id"]),
                    "image_path": str(item["image_path"]),
                    "label": str(item["label"]),
                    "score": float(np.clip(combined_scores[row], -1.0, 1.0)),
                }
            )
        return results
