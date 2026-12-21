"""Module lập chỉ mục và tìm kiếm ảnh tương tự sử dụng FAISS.

Phụ trách: Lê Duy Khánh (2351160532) - nhánh `feature/indexing-faiss`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from core.errors import IndexDimensionMismatchError, IndexNotFoundError
from core.features.fusion import FUSED_DIM

DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_images"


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
        # TODO: Lê Duy Khánh (2351160532) cài đặt khởi tạo `faiss.IndexFlatIP(self.dimension)`
        # và thêm toàn bộ ma trận vector `np.ascontiguousarray(vectors, dtype=np.float32)` vào index.
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise IndexDimensionMismatchError(
                f"Kỳ vọng ma trận vector (N, {self.dimension}), nhận được {vectors.shape}."
            )
        self._mock_vectors = np.asarray(vectors, dtype=np.float32)
        self.metadata = list(metadata)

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
        # TODO: Lê Duy Khánh (2351160532) cài đặt lưu index bằng `faiss.write_index`
        # và lưu metadata + vector gốc (hoặc dùng index.reconstruct) bằng `pickle.dump`.
        _ = (Path(index_path), Path(metadata_path))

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
        # TODO: Lê Duy Khánh (2351160532) cài đặt nạp file bằng `faiss.read_index` và `pickle.load`.
        idx_file = Path(index_path)
        meta_file = Path(metadata_path)
        if not idx_file.exists() or not meta_file.exists():
            raise IndexNotFoundError(
                f"Không tìm thấy chỉ mục tại '{idx_file}' hoặc metadata tại '{meta_file}'."
            )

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
        # TODO: Lê Duy Khánh (2351160532) cài đặt truy vấn `scores, indices = self.index.search(q, top_k)`
        # và ánh xạ kết quả sang danh sách dict chuẩn kèm `image_id`, `image_path`, `label`, `score`.
        q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q_vec.shape[0] != self.dimension:
            raise IndexDimensionMismatchError(
                f"Vector truy vấn có {q_vec.shape[0]} chiều, không khớp với index ({self.dimension} chiều)."
            )

        self._ensure_mock_catalog()
        if not self.metadata:
            return []

        k = max(1, min(int(top_k), len(self.metadata)))
        # Tạo điểm tương đồng giả lập phụ thuộc nhẹ vào query_vector để thấy sự thay đổi sau vòng Rocchio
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
        # TODO: Lê Duy Khánh (2351160532) cài đặt lấy vector bằng `self.index.reconstruct(int(image_id))`.
        if self._mock_vectors is not None and 0 <= image_id < len(self._mock_vectors):
            return self._mock_vectors[image_id]

        rng = np.random.default_rng(seed=int(image_id) + 42)
        vec = rng.random(self.dimension, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def get_total_images(self) -> int:
        """Trả về tổng số ảnh hiện có trong chỉ mục."""
        # TODO: Lê Duy Khánh (2351160532) trả về `int(self.index.ntotal)` khi đã nạp FAISS index thật.
        self._ensure_mock_catalog()
        return len(self.metadata)
