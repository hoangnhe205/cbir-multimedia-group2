"""Module lập chỉ mục và tìm kiếm ảnh tương tự sử dụng FAISS.

Phụ trách: Lê Duy Khánh (2351160532) - nhánh `feature/indexing-faiss`.
"""

from __future__ import annotations

import importlib
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from core.errors import CBIRError, IndexDimensionMismatchError, IndexNotFoundError
from core.features.fusion import FUSED_DIM

DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_images"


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
    """Quản lý chỉ mục vector FAISS (IndexFlatIP / Cosine Similarity) và metadata ảnh.

    Attributes:
        dimension: Số chiều của vector đặc trưng (mặc định 2302).
        metadata: Danh sách thông tin ảnh ánh xạ theo chỉ số FAISS (`image_id`).
    """

    def __init__(self, dimension: int = FUSED_DIM) -> None:
        """Khởi tạo đối tượng FaissIndexer.

        Args:
            dimension: Số chiều vector đặc trưng (mặc định `FUSED_DIM = 2302`).
        """
        if dimension <= 0:
            raise ValueError("dimension phải là số nguyên dương.")
        self.dimension: int = dimension
        self.index: Any = None
        self.metadata: List[Dict[str, Any]] = []
        self._mock_vectors: Optional[np.ndarray] = None

    def build_index(
        self,
        vectors: np.ndarray,
        metadata: List[Dict[str, Any]],
    ) -> None:
        """Xây dựng chỉ mục FAISS từ ma trận vector đặc trưng và danh sách metadata.

        Args:
            vectors: Ma trận 2D `np.ndarray` (`np.float32`), shape `(N, dimension)`, đã chuẩn hóa L2.
            metadata: Danh sách `N` phần tử dict gồm `{"image_path": str, "label": str}`.

        Raises:
            IndexDimensionMismatchError: Nếu số cột của `vectors` khác `self.dimension`.
        """
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise IndexDimensionMismatchError(
                f"Kỳ vọng ma trận vector (N, {self.dimension}), nhận được {vectors.shape}."
            )
        if len(metadata) != vectors.shape[0]:
            raise IndexDimensionMismatchError(
                f"Số metadata ({len(metadata)}) không khớp số vector ({vectors.shape[0]})."
            )
        if not np.isfinite(vectors).all():
            raise CBIRError("Ma trận vector chứa giá trị NaN hoặc vô cực.")

        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        np.divide(matrix, norms, out=matrix, where=norms > 0)
        normalized_metadata = _normalize_metadata(metadata, matrix.shape[0])

        faiss = _load_faiss()
        index = faiss.IndexFlatIP(self.dimension)
        if matrix.shape[0]:
            index.add(matrix)
        self.index = index
        self._mock_vectors = None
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

        if index.d != self.dimension:
            raise IndexDimensionMismatchError(
                f"Chỉ mục có {index.d} chiều, không khớp cấu hình ({self.dimension} chiều)."
            )
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise CBIRError("Chỉ mục FAISS phải sử dụng Inner Product để tính Cosine Similarity.")
        normalized_metadata = _normalize_metadata(metadata, index.ntotal)

        self.index = index
        self.metadata = normalized_metadata
        self._mock_vectors = None

    def _ensure_mock_catalog(self) -> None:
        """Nạp danh sách ảnh mẫu từ `data/sample_images/` để khung UI chạy được khi chưa có index thật."""
        if self.metadata:
            return
        if DEFAULT_SAMPLE_DIR.exists():
            sample_files = sorted(
                p for p in DEFAULT_SAMPLE_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            self.metadata = [
                {
                    "image_id": idx,
                    "image_path": str(path),
                    "label": path.stem.split("_")[-1],
                }
                for idx, path in enumerate(sample_files)
            ]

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
        q_vec = np.asarray(query_vector, dtype=np.float32)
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
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        if self.index is not None:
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

        self._ensure_mock_catalog()
        if not self.metadata:
            return []

        k = min(int(top_k), len(self.metadata))
        seed = int(abs(float(np.sum(q_vec[:16])) * 1000)) % len(self.metadata)
        ordered = self.metadata[seed:] + self.metadata[:seed]
        mock_results: List[Dict[str, Any]] = []
        for rank, item in enumerate(ordered[:k]):
            mock_score = round(max(0.10, 0.96 - rank * 0.08), 4)
            mock_results.append(
                {
                    "image_id": int(item.get("image_id", rank)),
                    "image_path": str(item["image_path"]),
                    "label": str(item.get("label", "unknown")),
                    "score": mock_score,
                }
            )
        return mock_results

    def get_vector_by_id(self, image_id: int) -> np.ndarray:
        """Lấy lại vector đặc trưng của một ảnh theo `image_id` để phục vụ phản hồi Rocchio.

        Args:
            image_id: Chỉ số định danh của ảnh trong chỉ mục FAISS.

        Returns:
            Vector 1D `np.ndarray` (`np.float32`), shape `(dimension,)`, đã chuẩn hóa L2.
        """
        if self.index is not None:
            for row, item in enumerate(self.metadata):
                if int(item["image_id"]) == int(image_id):
                    return np.asarray(self.index.reconstruct(row), dtype=np.float32)
            raise IndexNotFoundError(f"Không tìm thấy image_id={image_id} trong chỉ mục.")

        if self._mock_vectors is not None and 0 <= image_id < len(self._mock_vectors):
            return self._mock_vectors[image_id]

        self._ensure_mock_catalog()
        if image_id < 0 or image_id >= len(self.metadata):
            raise IndexNotFoundError(f"Không tìm thấy image_id={image_id} trong danh mục ảnh mẫu.")
        rng = np.random.default_rng(seed=int(image_id) + 42)
        vec = rng.random(self.dimension, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def get_total_images(self) -> int:
        """Trả về tổng số ảnh hiện có trong chỉ mục."""
        if self.index is not None:
            return int(self.index.ntotal)
        self._ensure_mock_catalog()
        return len(self.metadata)
