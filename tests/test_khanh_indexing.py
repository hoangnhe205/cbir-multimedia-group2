"""Kiểm thử hồi quy `core/indexing/indexer.py` (Lê Duy Khánh - 2351160532, đã merge PR #1).

Dùng 5 vector giả `(5, 2302)` và lưu `.faiss`/`.pkl` trong `tempfile.TemporaryDirectory()`
(không đụng vào `data/index/`).

Đối chiếu: README Mục 3.3 (metadata), 3.4 (FaissIndexer API), 3.5 (mã lỗi), BR06.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import IndexDimensionMismatchError, IndexNotFoundError  # noqa: E402
from core.indexing.indexer import FaissIndexer  # noqa: E402

DIM = 2302
N = 5
RESULT_KEYS = {"image_id", "image_path", "label", "score"}


def _fake_vectors(n: int = N, dim: int = DIM, seed: int = 2026) -> np.ndarray:
    mat = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return np.ascontiguousarray(mat, dtype=np.float32)


def _fake_metadata(base: Path, n: int = N):
    labels = ["red", "blue", "green", "red", "blue"]
    return [
        {"image_id": i, "image_path": str(base / f"img_{i}.png"), "label": labels[i % len(labels)]}
        for i in range(n)
    ]


class _CBIRAssertions(unittest.TestCase):
    def assertRaisesCode(self, exc_cls, code, func, *args, **kwargs):
        with self.assertRaises(exc_cls) as ctx:
            func(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception


class TestFaissIndexer(_CBIRAssertions):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.index_path = self.tmp / "test.faiss"
        self.meta_path = self.tmp / "test.pkl"
        self.vectors = _fake_vectors()
        self.metadata = _fake_metadata(self.tmp)

    def _built(self) -> FaissIndexer:
        idx = FaissIndexer(dimension=DIM)
        idx.build_index(self.vectors, self.metadata)
        return idx

    def _assert_search_results(self, results, expected_top_id, top_k):
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), top_k)
        for item in results:
            self.assertIsInstance(item, dict)
            self.assertTrue(RESULT_KEYS.issubset(item.keys()), f"Thiếu khóa: {RESULT_KEYS - item.keys()}")
            self.assertIsInstance(item["image_id"], int)
            self.assertIsInstance(item["image_path"], str)
            self.assertIsInstance(item["label"], str)
            self.assertIsInstance(item["score"], float)
        scores = [item["score"] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True), "Kết quả phải sắp xếp giảm dần theo score")
        self.assertEqual(results[0]["image_id"], expected_top_id)
        self.assertAlmostEqual(results[0]["score"], 1.0, places=4)

    # ---- build / search ---------------------------------------------------
    def test_build_and_search(self):
        idx = self._built()
        self.assertEqual(idx.get_total_images(), N)
        self._assert_search_results(idx.search(self.vectors[2], top_k=N), expected_top_id=2, top_k=N)
        self.assertEqual(len(idx.search(self.vectors[0], top_k=3)), 3)

    # ---- save / load ------------------------------------------------------
    def test_save_and_load_roundtrip(self):
        self._built().save_index(self.index_path, self.meta_path)
        self.assertTrue(self.index_path.exists())
        self.assertTrue(self.meta_path.exists())

        loaded = FaissIndexer(dimension=DIM)
        loaded.load_index(self.index_path, self.meta_path)
        self.assertEqual(loaded.get_total_images(), N)
        self.assertEqual([m["image_id"] for m in loaded.metadata], list(range(N)))
        self._assert_search_results(loaded.search(self.vectors[4], top_k=N), expected_top_id=4, top_k=N)

    # ---- get_vector_by_id -------------------------------------------------
    def test_get_vector_by_id(self):
        idx = self._built()
        vec = idx.get_vector_by_id(3)
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (DIM,))
        self.assertEqual(vec.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)
        np.testing.assert_allclose(vec, self.vectors[3], atol=1e-5)

    def test_get_vector_by_unknown_id_raises_not_found(self):
        self.assertRaisesCode(IndexNotFoundError, "ERR_INDEX_NOT_FOUND", self._built().get_vector_by_id, 999)

    # ---- lỗi thiếu file ---------------------------------------------------
    def test_load_missing_files_raises_not_found(self):
        idx = FaissIndexer(dimension=DIM)
        self.assertRaisesCode(
            IndexNotFoundError, "ERR_INDEX_NOT_FOUND", idx.load_index, self.index_path, self.meta_path
        )
        # Chỉ có .faiss, thiếu .pkl
        self._built().save_index(self.index_path, self.meta_path)
        self.meta_path.unlink()
        self.assertRaisesCode(
            IndexNotFoundError, "ERR_INDEX_NOT_FOUND", idx.load_index, self.index_path, self.meta_path
        )

    # ---- lỗi sai chiều ----------------------------------------------------
    def test_build_with_wrong_dimension_raises(self):
        idx = FaissIndexer(dimension=DIM)
        bad = _fake_vectors(dim=100)
        self.assertRaisesCode(
            IndexDimensionMismatchError, "ERR_INDEX_DIMENSION_MISMATCH", idx.build_index, bad, self.metadata
        )

    def test_search_with_wrong_dimension_raises(self):
        idx = self._built()
        self.assertRaisesCode(
            IndexDimensionMismatchError,
            "ERR_INDEX_DIMENSION_MISMATCH",
            idx.search,
            np.ones(100, dtype=np.float32),
        )

    def test_load_index_with_mismatched_dimension_raises(self):
        self._built().save_index(self.index_path, self.meta_path)
        other = FaissIndexer(dimension=100)
        self.assertRaisesCode(
            IndexDimensionMismatchError,
            "ERR_INDEX_DIMENSION_MISMATCH",
            other.load_index,
            self.index_path,
            self.meta_path,
        )


if __name__ == "__main__":
    unittest.main()
