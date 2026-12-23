"""Regression & feature tests for FAISS indexing (Flat/HNSW/IVFPQ, Late Fusion, Dynamic, Filter, Re-rank)."""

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
            {"image_id": 11, "image_path": "data/cats/red.jpg", "label": "red"},
            {"image_id": 22, "image_path": "data/dogs/green.jpg", "label": "green"},
            {"image_id": 33, "image_path": "data/cats/blue.jpg", "label": "blue"},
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

    def test_uninitialized_indexer_falls_back_to_sample_catalog(self) -> None:
        indexer = FaissIndexer(dimension=FUSED_DIM)
        total = indexer.get_total_images()
        self.assertGreater(total, 0)
        results = indexer.search(np.ones(FUSED_DIM, dtype=np.float32), top_k=3)
        self.assertEqual(len(results), 3)
        vec = indexer.get_vector_by_id(results[0]["image_id"])
        self.assertEqual(vec.shape, (FUSED_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        filtered = indexer.search(
            np.ones(FUSED_DIM, dtype=np.float32),
            top_k=3,
            labels=[results[0]["label"]],
        )
        self.assertTrue(filtered)
        self.assertTrue(all(item["label"] == results[0]["label"] for item in filtered))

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
        self.assertEqual(restored.index_type, "flat")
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

    def test_hnsw_build_search_and_load_detects_type_and_dimension(self) -> None:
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
            indexer = FaissIndexer(index_type="hnsw", ef_search=24)
            indexer.build_index(vectors, self.metadata)
            indexer.save_index(index_path, metadata_path)

            restored = FaissIndexer()
            restored.load_index(index_path, metadata_path)

        self.assertEqual(restored.index_type, "hnsw")
        self.assertEqual(restored.ef_search, 24)
        self.assertEqual(restored.dimension, 7)
        self.assertEqual(restored.search(vectors[1], top_k=1)[0]["image_id"], 22)

    def test_metadata_filtering_labels_and_posix_path_prefix(self) -> None:
        vectors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.1, 0.0],
                [0.98, 0.2, 0.0],
                [0.97, 0.3, 0.0],
                [0.1, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        metadata = [
            {"image_id": 0, "image_path": r"data\a\0.jpg", "label": "other"},
            {"image_id": 1, "image_path": r"data\a\1.jpg", "label": "other"},
            {"image_id": 2, "image_path": r"data\a\2.jpg", "label": "other"},
            {"image_id": 3, "image_path": r"data\b\3.jpg", "label": "target"},
            {"image_id": 4, "image_path": r"data\b\4.jpg", "label": "target"},
        ]
        indexer = FaissIndexer(dimension=3)
        indexer.build_index(vectors, metadata)

        # Even though rows 0..2 rank highest, expanding search_k must return both "target" items.
        res_label = indexer.search(vectors[0], top_k=2, labels=["target"])
        self.assertEqual([item["image_id"] for item in res_label], [3, 4])

        res_prefix = indexer.search(vectors[0], top_k=5, path_prefix="data/b/")
        self.assertEqual([item["image_id"] for item in res_prefix], [3, 4])

        self.assertEqual(indexer.search(vectors[0], top_k=2, labels=[]), [])
        self.assertEqual(indexer.search(vectors[0], top_k=2, labels=["missing"]), [])

    def test_incremental_add_and_remove_flat_and_hnsw(self) -> None:
        for index_type in ("flat", "hnsw"):
            with self.subTest(index_type=index_type):
                indexer = FaissIndexer(dimension=3, index_type=index_type, hnsw_m=8)
                indexer.build_index(self.vectors[:2], self.metadata[:2])

                added = indexer.add_vectors(self.vectors[2:], [self.metadata[2]])
                self.assertEqual(added, 1)
                self.assertEqual(indexer.get_total_images(), 3)

                # Reject duplicate image_id without mutating index.
                with self.assertRaises(CBIRError):
                    indexer.add_vectors(
                        np.array([[1.0, 1.0, 0.0]], dtype=np.float32),
                        [{"image_id": 11, "image_path": "dup.jpg", "label": "dup"}],
                    )
                self.assertEqual(indexer.get_total_images(), 3)

                removed = indexer.remove_by_ids([22, 999])
                self.assertEqual(removed, 1)
                self.assertEqual(indexer.get_total_images(), 2)
                self.assertEqual([m["image_id"] for m in indexer.metadata], [11, 33])
                self.assertEqual(indexer.search(self.vectors[2], top_k=1)[0]["image_id"], 33)
                with self.assertRaises(IndexNotFoundError):
                    indexer.get_vector_by_id(22)

    def test_ivfpq_padding_exact_vectors_add_remove_and_rerank(self) -> None:
        rng = np.random.default_rng(7)
        raw_dim = FUSED_DIM  # 2302 = 2 * 1151, not divisible by pq_m=8 -> requires zero-padding.
        vectors = rng.normal(size=(80, raw_dim)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        metadata = [
            {"image_id": i, "image_path": f"data/c{i % 4}/img_{i}.jpg", "label": f"c{i % 4}"}
            for i in range(80)
        ]

        flat = FaissIndexer(dimension=raw_dim, index_type="flat")
        flat.build_index(vectors, metadata)

        ivfpq = FaissIndexer(dimension=raw_dim, index_type="ivfpq", nlist=4, pq_m=8, pq_nbits=4, nprobe=4)
        with self.assertRaises(CBIRError):
            ivfpq.build_index(vectors[:2], metadata[:2])

        ivfpq.build_index(vectors, metadata)
        self.assertEqual(ivfpq.dimension, raw_dim)
        self.assertEqual(ivfpq.index.d, 2304)  # padded to multiple of 8

        with tempfile.TemporaryDirectory() as temp_dir:
            idx_path = Path(temp_dir) / "corel_ivfpq.faiss"
            meta_path = Path(temp_dir) / "metadata.pkl"
            ivfpq.save_index(idx_path, meta_path)
            self.assertTrue((Path(temp_dir) / "corel_ivfpq.vectors.npy").exists())

            restored = FaissIndexer()
            restored.load_index(idx_path, meta_path)

        self.assertEqual(restored.index_type, "ivfpq")
        self.assertEqual(restored.dimension, raw_dim)
        np.testing.assert_allclose(restored.get_vector_by_id(15), vectors[15], atol=1e-5)

        query = vectors[10]
        flat_top = flat.search(query, top_k=5)
        reranked_top = restored.search(query, top_k=5, rerank=True, candidate_k=80)
        self.assertEqual([r["image_id"] for r in reranked_top], [r["image_id"] for r in flat_top])
        np.testing.assert_allclose(
            [r["score"] for r in reranked_top],
            [r["score"] for r in flat_top],
            atol=1e-5,
        )

        # Dynamic add & remove keep IDs compacted and exact vectors aligned.
        extra = rng.normal(size=(1, raw_dim)).astype(np.float32)
        extra /= np.linalg.norm(extra, axis=1, keepdims=True)
        restored.add_vectors(extra, [{"image_id": 100, "image_path": "new.jpg", "label": "new"}])
        self.assertEqual(restored.get_total_images(), 81)
        removed = restored.remove_by_ids([0, 10])
        self.assertEqual(removed, 2)
        self.assertEqual(restored.get_total_images(), 79)
        np.testing.assert_allclose(restored.get_vector_by_id(100), extra[0], atol=1e-5)
        self.assertEqual(restored.search(extra[0], top_k=1, rerank=True, candidate_k=79)[0]["image_id"], 100)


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

    def test_append_adds_only_new_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "a_red.jpg").touch()
            index_path = root / "index" / "cbir.faiss"
            meta_path = root / "index" / "metadata.pkl"

            def fake_extract(image_name: str, weights: tuple[float, float, float]) -> np.ndarray:
                vec = np.zeros(FUSED_DIM, dtype=np.float32)
                vec[0 if image_name == "a_red" else 1] = 1.0
                return vec

            with (
                patch("scripts.build_index.load_and_preprocess_image", side_effect=lambda p, filename=None: Path(p).stem),
                patch("scripts.build_index.extract_all_features", side_effect=fake_extract),
            ):
                first = build_offline_index(dataset, index_path, meta_path)
                (dataset / "b_blue.jpg").touch()
                second = build_offline_index(dataset, index_path, meta_path, append=True)

            self.assertEqual(first["total_indexed"], 1)
            self.assertEqual(second["total_indexed"], 1)
            self.assertEqual(second["skipped"], 1)
            indexer = FaissIndexer()
            indexer.load_index(index_path, meta_path)
            self.assertEqual(indexer.get_total_images(), 2)
            self.assertEqual([m["image_id"] for m in indexer.metadata], [0, 1])

    def test_late_fusion_changes_ranking_filter_and_dynamic_update(self) -> None:
        metadata = [
            {"image_id": 0, "image_path": "data/hsv/0.jpg", "label": "hsv"},
            {"image_id": 1, "image_path": "data/lbp/1.jpg", "label": "lbp"},
            {"image_id": 2, "image_path": "data/other/2.jpg", "label": "other"},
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
            filtered = fusion.search_late_fusion(
                [1, 0], [1, 0], [1, 0], weights=(1, 0, 0), top_k=2, labels=["other"]
            )
            self.assertEqual([r["image_id"] for r in filtered], [2])

            new_vec = np.array([[0.9, 0.43589]], dtype=np.float32)
            added = fusion.add_vectors(
                new_vec, new_vec, new_vec,
                [{"image_id": 9, "image_path": "data/new/9.jpg", "label": "new"}],
            )
            self.assertEqual(added, 1)
            removed = fusion.remove_by_ids([0])
            self.assertEqual(removed, 1)
            after = fusion.search_late_fusion([1, 0], [1, 0], [1, 0], weights=(1, 0, 0), top_k=1)

        self.assertEqual(hsv_result[0]["image_id"], 0)
        self.assertEqual(lbp_result[0]["image_id"], 1)
        self.assertEqual(after[0]["image_id"], 9)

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

    def test_clip_mode_fails_fast_when_deep_module_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "sample.jpg").touch()
            with patch("scripts.build_index.load_and_preprocess_image") as mock_load:
                with self.assertRaises(CBIRError):
                    build_offline_index(
                        dataset,
                        root / "index" / "cbir.faiss",
                        root / "index" / "metadata.pkl",
                        mode="clip",
                    )
                mock_load.assert_not_called()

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
