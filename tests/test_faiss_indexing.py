"""Regression tests for FAISS indexing and the offline indexing pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from core.errors import CBIRError, FeatureExtractionError, IndexDimensionMismatchError, IndexNotFoundError
from core.features.fusion import FUSED_DIM
from core.indexing.indexer import FaissIndexer, MultiIndexLateFusion
from scripts.build_index import build_offline_index


class FaissIndexerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = [
            {"image_id": 11, "image_path": "red.jpg", "label": "red"},
            {"image_id": 22, "image_path": "green.jpg", "label": "green"},
            {"image_id": 33, "image_path": "blue.jpg", "label": "blue"},
        ]
        self.vectors = np.array(
            [[4.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]],
            dtype=np.float32,
        )

    def test_build_search_and_vector_lookup(self) -> None:
        original_vectors = self.vectors.copy()
        indexer = FaissIndexer(dimension=3)
        indexer.build_index(self.vectors, self.metadata)

        results = indexer.search(np.array([0.1, 1.0, 0.0]), top_k=2)

        self.assertEqual([result["image_id"] for result in results], [22, 11])
        self.assertGreater(results[0]["score"], 0.99)
        np.testing.assert_array_equal(self.vectors, original_vectors)
        np.testing.assert_allclose(indexer.get_vector_by_id(22), [0.0, 1.0, 0.0])
        self.assertEqual(indexer.get_total_images(), 3)

    def test_save_and_load_round_trip(self) -> None:
        indexer = FaissIndexer(dimension=3)
        indexer.build_index(self.vectors, self.metadata)

        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "nested" / "test.faiss"
            metadata_path = Path(temp_dir) / "nested" / "metadata.pkl"
            indexer.save_index(index_path, metadata_path)

            restored = FaissIndexer(dimension=3)
            restored.load_index(index_path, metadata_path)

        result = restored.search(np.array([0.0, 0.0, 1.0]), top_k=1)
        self.assertEqual(result[0]["image_id"], 33)
        self.assertEqual(restored.get_total_images(), 3)
        np.testing.assert_allclose(restored.get_vector_by_id(11), [1.0, 0.0, 0.0])

    def test_rejects_dimension_mismatch_and_invalid_queries(self) -> None:
        indexer = FaissIndexer(dimension=3)
        with self.assertRaises(IndexDimensionMismatchError):
            indexer.build_index(np.ones((2, 4), dtype=np.float32), self.metadata[:2])

        indexer.build_index(self.vectors, self.metadata)
        with self.assertRaises(IndexDimensionMismatchError):
            indexer.search(np.ones(2, dtype=np.float32))
        with self.assertRaises(CBIRError):
            indexer.search(np.array([np.nan, 0.0, 0.0]), top_k=1)
        with self.assertRaises(CBIRError):
            indexer.search(np.ones(3, dtype=np.float32), top_k=0)

    def test_empty_index_and_missing_vector_id(self) -> None:
        indexer = FaissIndexer(dimension=3)
        indexer.build_index(np.empty((0, 3), dtype=np.float32), [])

        self.assertEqual(indexer.search(np.ones(3, dtype=np.float32)), [])
        with self.assertRaises(IndexNotFoundError):
            indexer.get_vector_by_id(99)

    def test_rejects_non_finite_index_vectors(self) -> None:
        indexer = FaissIndexer(dimension=3)
        vectors = np.array([[np.inf, 0.0, 0.0]], dtype=np.float32)
        with self.assertRaises(CBIRError):
            indexer.build_index(vectors, self.metadata[:1])

    def test_hnsw_build_search_and_load_detects_dimension(self) -> None:
        indexer = FaissIndexer(dimension=3, index_type="hnsw", hnsw_m=8, ef_search=32)
        indexer.build_index(self.vectors, self.metadata)

        results = indexer.search(np.array([0.0, 1.0, 0.0]), top_k=3)

        self.assertEqual(results[0]["image_id"], 22)
        self.assertEqual(
            [result["score"] for result in results],
            sorted((result["score"] for result in results), reverse=True),
        )
        self.assertEqual(indexer.index.metric_type, faiss.METRIC_INNER_PRODUCT)
        self.assertEqual(indexer.index.hnsw.efSearch, 32)
        self.assertEqual(indexer.index.hnsw.efConstruction, 200)

        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "clip.faiss"
            metadata_path = Path(temp_dir) / "metadata.pkl"
            vectors = np.eye(3, 7, dtype=np.float32)
            indexer = FaissIndexer()
            indexer.build_index(vectors, self.metadata)
            indexer.save_index(index_path, metadata_path)

            restored = FaissIndexer()
            restored.load_index(index_path, metadata_path)

        self.assertEqual(restored.dimension, 7)
        self.assertEqual(restored.search(vectors[1], top_k=1)[0]["image_id"], 22)


class OfflineIndexTests(unittest.TestCase):
    def test_indexes_nested_labels_and_skips_cbir_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            (dataset / "class-a").mkdir(parents=True)
            (dataset / "class-b").mkdir()
            (dataset / "class-a" / "good.jpg").touch()
            (dataset / "class-b" / "bad.jpg").touch()

            def fake_load(source: Path, filename: str | None = None) -> str:
                self.assertEqual(filename, Path(source).name)
                return Path(source).stem

            def fake_extract(image_name: str, weights: tuple[float, float, float]) -> np.ndarray:
                self.assertEqual(len(weights), 3)
                if image_name == "bad":
                    raise FeatureExtractionError("Invalid fixture image.")
                vector = np.zeros(FUSED_DIM, dtype=np.float32)
                vector[0] = 1.0
                return vector

            index_path = root / "index" / "test.faiss"
            metadata_path = root / "index" / "metadata.pkl"
            with (
                patch("scripts.build_index.load_and_preprocess_image", side_effect=fake_load),
                patch("scripts.build_index.extract_all_features", side_effect=fake_extract),
            ):
                summary = build_offline_index(dataset, index_path, metadata_path)

            self.assertEqual(summary["total_indexed"], 1)
            self.assertEqual(summary["skipped"], 1)
            indexer = FaissIndexer()
            indexer.load_index(index_path, metadata_path)
            self.assertEqual(indexer.metadata[0]["label"], "class-a")
            self.assertEqual(indexer.metadata[0]["image_id"], 0)

    def test_late_fusion_changes_ranking_without_rebuilding(self) -> None:
        metadata = [
            {"image_id": 0, "image_path": "hsv.jpg", "label": "hsv"},
            {"image_id": 1, "image_path": "lbp.jpg", "label": "lbp"},
            {"image_id": 2, "image_path": "other.jpg", "label": "other"},
        ]
        hsv_vectors = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        lbp_vectors = np.array([[0, 1], [1, 0], [-1, 0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            meta_path = root / "metadata.pkl"
            for name, vectors in (("hsv", hsv_vectors), ("lbp", lbp_vectors), ("hog", hsv_vectors)):
                indexer = FaissIndexer(dimension=2)
                indexer.build_index(vectors, metadata)
                indexer.save_index(root / f"cbir_{name}.faiss", meta_path)

            fusion = MultiIndexLateFusion()
            fusion.load_indices(
                root / "cbir_hsv.faiss",
                root / "cbir_lbp.faiss",
                root / "cbir_hog.faiss",
                meta_path,
            )
            hsv_result = fusion.search_late_fusion(
                [1, 0], [1, 0], [1, 0], weights=(1, 0, 0), top_k=1
            )
            lbp_result = fusion.search_late_fusion(
                [1, 0], [1, 0], [1, 0], weights=(0, 1, 0), top_k=1
            )

        self.assertEqual(hsv_result[0]["image_id"], 0)
        self.assertEqual(lbp_result[0]["image_id"], 1)

    def test_late_mode_writes_separate_indexes_with_synchronized_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "first.jpg").touch()
            (dataset / "bad.jpg").touch()

            def fake_load(source: Path, filename: str | None = None) -> str:
                return Path(source).stem

            def fake_hsv(image_name: str) -> np.ndarray:
                vector = np.zeros(512, dtype=np.float32)
                vector[0] = 1
                return vector

            def fake_lbp(image_name: str) -> np.ndarray:
                if image_name == "bad":
                    raise FeatureExtractionError("Invalid fixture image.")
                vector = np.zeros(26, dtype=np.float32)
                vector[0] = 1
                return vector

            def fake_hog(image_name: str) -> np.ndarray:
                vector = np.zeros(1764, dtype=np.float32)
                vector[0] = 1
                return vector

            with (
                patch("scripts.build_index.load_and_preprocess_image", side_effect=fake_load),
                patch("scripts.build_index.extract_hsv_histogram", side_effect=fake_hsv),
                patch("scripts.build_index.extract_lbp_features", side_effect=fake_lbp),
                patch("scripts.build_index.extract_hog_features", side_effect=fake_hog),
            ):
                summary = build_offline_index(
                    dataset,
                    root / "index" / "cbir.faiss",
                    root / "index" / "metadata.pkl",
                    mode="late",
                )

            self.assertEqual(summary["total_indexed"], 1)
            self.assertEqual(summary["skipped"], 1)
            for name, dimension in (("hsv", 512), ("lbp", 26), ("hog", 1764)):
                indexer = FaissIndexer(dimension=dimension)
                indexer.load_index(
                    root / "index" / f"cbir_{name}.faiss",
                    root / "index" / "metadata.pkl",
                )
                self.assertEqual(indexer.get_total_images(), 1)
                self.assertEqual(indexer.metadata[0]["image_id"], 0)

    def test_clip_mode_is_lazy_and_loads_dynamic_dimension(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "sample.jpg").touch()
            with (
                patch("scripts.build_index.load_and_preprocess_image", return_value=np.zeros((2, 2, 3))),
                patch(
                    "scripts.build_index._extract_clip_features",
                    return_value=np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                ),
            ):
                summary = build_offline_index(
                    dataset,
                    root / "index" / "cbir.faiss",
                    root / "index" / "metadata.pkl",
                    mode="clip",
                )

            indexer = FaissIndexer()
            indexer.load_index(
                root / "index" / "cbir_clip.faiss",
                root / "index" / "metadata.pkl",
            )
            result = indexer.search(np.array([1, 0, 0, 0, 0], dtype=np.float32), top_k=1)

        self.assertEqual(summary["total_indexed"], 1)
        self.assertEqual(indexer.dimension, 5)
        self.assertEqual(result[0]["image_path"], str(dataset / "sample.jpg"))


if __name__ == "__main__":
    unittest.main()
