"""Unit test & UI integration test cho các tính năng v2.0 (Phần 1) trên `app.py`.

Nhánh: `feat/v2-ui-explainable`.
Phạm vi kiểm thử:
    1. Logic tính huy hiệu biến động thứ hạng Rocchio (`▲ +X`, `▼ -X`, `= 0`, `Mới`).
    2. Cơ chế fallback an toàn cho Explainable CBIR (HSV, LBP, HOG), Dynamic Late Fusion,
       CLIP Text-to-Image và Pseudo-Relevance Feedback (PRF).
    3. Kiểm thử UI bằng `AppTest`: trạng thái mặc định phải là `Thủ công (Early Fusion - v1.0)`,
       chuyển sang Late Fusion / CLIP không crash và hiển thị thông báo hướng dẫn,
       chạy PRF cập nhật vòng và lưu `prev_rank_map`.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from core.indexing.indexer import FaissIndexer, MultiIndexLateFusion  # noqa: E402
from scripts.build_index import build_offline_index  # noqa: E402

APP_PATH = ROOT / "app.py"
TIMEOUT_S = 60


class TestRankDeltaLogic(unittest.TestCase):
    """Kiểm thử logic tính huy hiệu tăng/giảm hạng Rocchio (1-based)."""

    def test_build_rank_map_is_one_based(self):
        results = [
            {"image_id": 10, "label": "red", "score": 0.95},
            {"image_id": 20, "label": "blue", "score": 0.85},
            {"image_id": 30, "label": "green", "score": 0.75},
        ]
        self.assertEqual(app.build_rank_map(results), {"10": 1, "20": 2, "30": 3})

    def test_rank_up_badge(self):
        prev_map = {"101": 5, "102": 2}
        badge = app.compute_rank_delta(101, current_rank=1, prev_rank_map=prev_map)
        self.assertEqual(badge["status"], "up")
        self.assertEqual(badge["delta"], 4)
        self.assertEqual(badge["label"], "▲ +4")
        html = app.format_rank_delta_badge_html(badge)
        self.assertIn("▲ +4", html)
        self.assertIn(badge["color"], html)

    def test_rank_down_badge(self):
        prev_map = {"101": 2, "102": 5}
        badge = app.compute_rank_delta(101, current_rank=4, prev_rank_map=prev_map)
        self.assertEqual(badge["status"], "down")
        self.assertEqual(badge["delta"], -2)
        self.assertEqual(badge["label"], "▼ -2")

    def test_rank_unchanged_badge(self):
        prev_map = {"101": 3}
        badge = app.compute_rank_delta(101, current_rank=3, prev_rank_map=prev_map)
        self.assertEqual(badge["status"], "same")
        self.assertEqual(badge["delta"], 0)
        self.assertEqual(badge["label"], "= 0")

    def test_rank_new_entry_badge(self):
        prev_map = {"101": 1, "102": 2}
        badge = app.compute_rank_delta(999, current_rank=3, prev_rank_map=prev_map)
        self.assertEqual(badge["status"], "new")
        self.assertIsNone(badge["delta"])
        self.assertEqual(badge["label"], "Mới")


class TestV2GracefulFallbacks(unittest.TestCase):
    """Kiểm thử nạp động và fallback an toàn khi module v2.0 của thành viên khác chưa merge."""

    def test_late_fusion_unavailable_without_class_or_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_files = {
                "hsv": tmp / "cbir_hsv.faiss",
                "lbp": tmp / "cbir_lbp.faiss",
                "hog": tmp / "cbir_hog.faiss",
            }
            ok, msg, cls = app.check_late_fusion_availability(
                index_files=missing_files,
                metadata_file=tmp / "metadata.pkl",
            )
            self.assertFalse(ok)
            self.assertIsNone(cls)
            self.assertIn("MultiIndexLateFusion", msg)
            self.assertIn("cbir_hsv.faiss", msg)
            self.assertIn("cbir_lbp.faiss", msg)
            self.assertIn("cbir_hog.faiss", msg)

    def test_late_fusion_integration_with_multi_index_late_fusion(self):
        """Tích hợp thực tế: build 3 chỉ mục late fusion thật và gọi qua app.py -> MultiIndexLateFusion."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_file = tmp / "metadata.pkl"
            summary = build_offline_index(
                dataset_dir=app.SAMPLE_IMAGES_DIR,
                index_path=tmp / "cbir.faiss",
                metadata_path=meta_file,
                mode="late",
            )
            self.assertGreaterEqual(summary["total_indexed"], 3)

            late_files = {
                "hsv": tmp / "cbir_hsv.faiss",
                "lbp": tmp / "cbir_lbp.faiss",
                "hog": tmp / "cbir_hog.faiss",
            }
            for path in late_files.values():
                self.assertTrue(path.exists(), f"Thiếu file chỉ mục {path.name}")

            ok, msg, late_cls = app.check_late_fusion_availability(
                index_files=late_files,
                metadata_file=meta_file,
            )
            self.assertTrue(ok, msg)
            self.assertIs(late_cls, MultiIndexLateFusion)

            sample_red = app.SAMPLE_IMAGES_DIR / "sample_red.png"
            img_rgb = app.load_and_preprocess_image(sample_red, filename=sample_red.name)

            fake_state: dict = {}
            with mock.patch.object(app.st, "session_state", fake_state):
                results = app._run_late_fusion_search(
                    late_cls=late_cls,
                    img_rgb=img_rgb,
                    weights_raw=(0.8, 0.1, 0.1),
                    top_k=3,
                    index_files=late_files,
                    metadata_file=meta_file,
                )
                cached_indexer = fake_state.get("late_fusion_indexer")
                self.assertIsInstance(cached_indexer, MultiIndexLateFusion)

                results_reweighted = app._run_late_fusion_search(
                    late_cls=late_cls,
                    img_rgb=img_rgb,
                    weights_raw=(0.2, 0.4, 0.4),
                    top_k=3,
                    index_files=late_files,
                    metadata_file=meta_file,
                )
                self.assertIs(fake_state.get("late_fusion_indexer"), cached_indexer)

            self.assertEqual(len(results), 3)
            self.assertEqual(len(results_reweighted), 3)
            scores = [item["score"] for item in results]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for item in results:
                self.assertEqual(set(item.keys()), {"image_id", "image_path", "label", "score"})
                self.assertGreaterEqual(item["score"], -1.0)
                self.assertLessEqual(item["score"], 1.0)
            self.assertEqual(results[0]["label"], "red")
            self.assertGreaterEqual(results[0]["score"], 0.99)

    def test_late_fusion_compat_fallback_for_legacy_late_fusion_indexer(self):
        """Giữ tương thích ngược nếu môi trường chỉ cung cấp lớp `LateFusionIndexer`."""

        class DummyLateFusionIndexer:
            def __init__(self):
                self.loaded_paths = None

            def load_indexes(self, hsv_index_path, lbp_index_path, hog_index_path, metadata_path):
                self.loaded_paths = (hsv_index_path, lbp_index_path, hog_index_path, metadata_path)

            def search(self, query_vectors, weights, top_k=10):
                return [
                    {
                        "image_id": 0,
                        "image_path": "dummy.png",
                        "label": "red",
                        "score": 0.95,
                    }
                ][:top_k]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            late_files = {
                "hsv": tmp / "cbir_hsv.faiss",
                "lbp": tmp / "cbir_lbp.faiss",
                "hog": tmp / "cbir_hog.faiss",
            }
            meta_file = tmp / "metadata.pkl"
            for path in (*late_files.values(), meta_file):
                path.write_bytes(b"placeholder")

            fake_module = types.SimpleNamespace(LateFusionIndexer=DummyLateFusionIndexer)
            with mock.patch.object(app, "indexer_module", fake_module):
                ok, _, late_cls = app.check_late_fusion_availability(
                    index_files=late_files,
                    metadata_file=meta_file,
                )
            self.assertTrue(ok)
            self.assertIs(late_cls, DummyLateFusionIndexer)

            sample_red = app.SAMPLE_IMAGES_DIR / "sample_red.png"
            img_rgb = app.load_and_preprocess_image(sample_red, filename=sample_red.name)
            fake_state: dict = {}
            with mock.patch.object(app.st, "session_state", fake_state):
                results = app._run_late_fusion_search(
                    late_cls=late_cls,
                    img_rgb=img_rgb,
                    weights_raw=(0.4, 0.3, 0.3),
                    top_k=1,
                    index_files=late_files,
                    metadata_file=meta_file,
                )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["label"], "red")
            self.assertIsInstance(fake_state["late_fusion_indexer"], DummyLateFusionIndexer)

    def test_clip_unavailable_without_import_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ok, msg, mod = app.check_clip_availability(
                clip_index_file=tmp / "cbir_clip.faiss",
                metadata_file=tmp / "metadata.pkl",
            )
            self.assertFalse(ok)
            self.assertIsNone(mod)
            self.assertIn("requirements-dl.txt", msg)
            self.assertIn("cbir_clip.faiss", msg)

    def test_clip_unavailable_when_is_clip_available_returns_false(self):
        fake_deep = types.SimpleNamespace(is_clip_available=lambda: False)
        with mock.patch("app.importlib.import_module", return_value=fake_deep):
            ok, msg, mod = app.check_clip_availability()
        self.assertFalse(ok)
        self.assertIsNone(mod)
        self.assertIn("requirements-dl.txt", msg)

    def test_explainable_visuals_fallback_and_dynamic_hook(self):
        rng = np.random.default_rng(7)
        img_rgb = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)

        # Kiểm tra đầu ra trực quan hóa cho cả chế độ hàm thật v2.0 lẫn fallback nội bộ
        visuals = app.generate_explainable_visuals(img_rgb)
        self.assertEqual(set(visuals.keys()), {"hsv", "lbp", "hog"})
        for key in ("hsv", "lbp", "hog"):
            vis_img = visuals[key]["image"]
            self.assertIsInstance(vis_img, (bytes, np.ndarray))
            if isinstance(vis_img, bytes):
                self.assertGreater(len(vis_img), 100)
            else:
                self.assertEqual(vis_img.dtype, np.uint8)
                self.assertGreater(vis_img.size, 0)

        # Khi module v2.0 đã có visualize_lbp -> ưu tiên gọi hàm đó (is_fallback=False)
        custom_lbp = np.full((64, 64, 3), 128, dtype=np.uint8)
        with mock.patch.object(app.texture_module, "visualize_lbp", create=True, return_value=custom_lbp):
            visuals_synced = app.generate_explainable_visuals(img_rgb)
        self.assertFalse(visuals_synced["lbp"]["is_fallback"])
        np.testing.assert_array_equal(visuals_synced["lbp"]["image"], custom_lbp)

    def test_prf_fallback_and_dynamic_hook(self):
        indexer = FaissIndexer(dimension=16)
        vecs = np.eye(16, dtype=np.float32)[:5]
        meta = [{"image_id": i, "image_path": f"img_{i}.png", "label": "cat"} for i in range(5)]
        indexer.build_index(vecs, meta)
        q_vec = vecs[0].copy()
        results = indexer.search(q_vec, top_k=4)

        new_vec, actual_m, used_fallback = app.run_pseudo_relevance_feedback(
            query_vector=q_vec,
            results=results,
            indexer=indexer,
            top_m=2,
        )
        self.assertEqual(actual_m, 2)
        self.assertEqual(new_vec.shape, (16,))
        self.assertAlmostEqual(float(np.linalg.norm(new_vec)), 1.0, places=4)
        if not hasattr(app.rocchio_module, "pseudo_relevance_feedback"):
            self.assertTrue(used_fallback)

        # Khi module v2.0 có hàm pseudo_relevance_feedback -> ưu tiên gọi
        sentinel = vecs[1].copy()
        with mock.patch.object(
            app.rocchio_module,
            "pseudo_relevance_feedback",
            create=True,
            return_value=sentinel,
        ):
            hooked_vec, hooked_m, hooked_fb = app.run_pseudo_relevance_feedback(
                query_vector=q_vec,
                results=results,
                indexer=indexer,
                top_m=3,
            )
        self.assertFalse(hooked_fb)
        self.assertEqual(hooked_m, 3)
        np.testing.assert_array_equal(hooked_vec, sentinel)

    def test_export_csv_and_png_helpers(self):
        rows = [{"Vòng": "Vòng 0", "Precision@K": "80.00%"}]
        csv_bytes = app._round_history_to_csv_bytes(rows)
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn("Vòng 0", csv_bytes.decode("utf-8-sig"))

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0.5, 0.8])
        png_bytes = app._figure_to_png_bytes(fig)
        plt.close(fig)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))


class TestUiV2ExplainableAppTest(unittest.TestCase):
    """Kiểm thử giao diện Streamlit v2.0 qua AppTest."""

    def _run(self, at: AppTest) -> AppTest:
        at.run(timeout=TIMEOUT_S)
        self.assertFalse(at.exception, f"app.py bị crash: {[e.value for e in at.exception]}")
        return at

    def _new_app(self) -> AppTest:
        at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S)
        return self._run(at)

    def test_default_search_mode_is_early_fusion_v1(self):
        at = self._new_app()
        self.assertEqual(at.session_state["search_mode"], app.SEARCH_MODE_EARLY_FUSION)
        radios = [r for r in at.sidebar.radio if r.label == "Chế độ tìm kiếm"]
        self.assertEqual(len(radios), 1)
        self.assertEqual(radios[0].value, app.SEARCH_MODE_EARLY_FUSION)

    def test_switching_to_late_fusion_and_clip_is_graceful(self):
        at = self._new_app()
        mode_radio = [r for r in at.sidebar.radio if r.label == "Chế độ tìm kiếm"][0]

        # Chuyển sang Dynamic Late Fusion (v2.0) -> không crash; chấp nhận cả info (thiếu file) lẫn success (đã có file)
        mode_radio.set_value(app.SEARCH_MODE_LATE_FUSION)
        self._run(at)
        self.assertEqual(at.session_state["search_mode"], app.SEARCH_MODE_LATE_FUSION)
        all_late_msgs = (
            [i.value for i in at.info]
            + [i.value for i in at.sidebar.info]
            + [s.value for s in at.success]
            + [s.value for s in at.sidebar.success]
        )
        self.assertTrue(
            any(
                "Late Fusion" in msg
                or "MultiIndexLateFusion" in msg
                or "LateFusionIndexer" in msg
                for msg in all_late_msgs
            ),
            f"Thiếu thông báo trạng thái/hướng dẫn Late Fusion: {all_late_msgs}",
        )

        # Chuyển sang CLIP Text-to-Image (v2.0) -> không ImportError, có ô text_input & thông báo trạng thái
        mode_radio = [r for r in at.sidebar.radio if r.label == "Chế độ tìm kiếm"][0]
        mode_radio.set_value(app.SEARCH_MODE_CLIP)
        self._run(at)
        self.assertEqual(at.session_state["search_mode"], app.SEARCH_MODE_CLIP)
        clip_inputs = [t for t in at.text_input if "CLIP" in t.label]
        self.assertTrue(clip_inputs, "Phải hiển thị ô nhập văn bản khi ở chế độ CLIP")
        all_clip_msgs = (
            [i.value for i in at.info]
            + [i.value for i in at.sidebar.info]
            + [s.value for s in at.success]
            + [s.value for s in at.sidebar.success]
        )
        self.assertTrue(
            any("CLIP" in msg or "requirements-dl.txt" in msg for msg in all_clip_msgs),
            f"Thiếu thông báo trạng thái/hướng dẫn CLIP: {all_clip_msgs}",
        )

    def test_search_then_prf_updates_round_and_prev_rank_map(self):
        at = self._new_app()
        sample_select = [s for s in at.selectbox if s.label == "Hoặc chọn nhanh ảnh mẫu:"][0]
        sample_select.set_value("sample_red.png")
        self._run(at)

        search_btn = [b for b in at.button if b.label == "Tìm kiếm ảnh tương tự (Vòng 0)"][0]
        search_btn.click()
        self._run(at)

        self.assertEqual(at.session_state["feedback_round"], 0)
        self.assertEqual(at.session_state["prev_rank_map"], {})
        self.assertTrue(at.session_state["search_results"])

        prf_btns = [b for b in at.button if b.label.startswith("Tinh chỉnh tự động (PRF")]
        self.assertTrue(prf_btns, "Phải có nút Tinh chỉnh tự động (PRF)")
        prf_btns[0].click()
        self._run(at)

        self.assertEqual(at.session_state["feedback_round"], 1)
        self.assertTrue(at.session_state["prev_rank_map"], "Sau PRF phải lưu prev_rank_map của vòng trước")
        self.assertEqual(min(at.session_state["prev_rank_map"].values()), 1)


if __name__ == "__main__":
    unittest.main()
