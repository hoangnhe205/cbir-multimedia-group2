"""Kiểm thử tổng hợp cho v2.0 Phần 2 (`feat/v2-api-crop-ui`).

Phạm vi kiểm thử:
    1. Logic cắt ảnh Crop-to-Search (tọa độ hợp lệ, biên, ngoại lệ, vẽ khung xem trước).
    2. Nạp bảng CSV & 4 biểu đồ benchmark từ `data/benchmark/`.
    3. Kết nối lọc theo nhãn lớp (metadata), Re-ranking, quản trị chỉ mục động (thêm/xóa),
       Linear SVM Active Learning và nạp động an toàn module Đợt 3 trên `app.py`.
    4. Kiểm thử toàn bộ REST API FastAPI (`/health`, `/search`, `/search/text`,
       `/index/add`, `/index/{image_id}`, `/docs`) bằng `TestClient` trên chỉ mục tạm.
    5. Kiểm tra cấu hình và cú pháp `Dockerfile`, `docker-compose.yml`, `.dockerignore`.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from api.server import create_app  # noqa: E402
from core.errors import InvalidFeedbackError, InvalidImageError  # noqa: E402
from core.features.fusion import FUSED_DIM  # noqa: E402
from core.indexing.indexer import FaissIndexer  # noqa: E402
from scripts.build_index import build_offline_index  # noqa: E402

APP_PATH = ROOT / "app.py"
TIMEOUT_S = 60


class TestCropToSearchLogic(unittest.TestCase):
    """Kiểm thử logic cắt vùng ảnh Crop-to-Search và vẽ khung xem trước."""

    def test_crop_valid_quadrant_and_resize(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[:100, :100] = (255, 0, 0)  # Góc trên trái: đỏ
        img[100:, 100:] = (0, 0, 255)  # Góc dưới phải: xanh dương

        cropped_tl = app.crop_image_by_ratio(img, 0.0, 0.0, 0.5, 0.5)
        self.assertEqual(cropped_tl.shape, (256, 256, 3))
        self.assertEqual(cropped_tl.dtype, np.uint8)
        self.assertGreater(float(cropped_tl[:, :, 0].mean()), 240.0)
        self.assertLess(float(cropped_tl[:, :, 2].mean()), 15.0)

        cropped_br = app.crop_image_by_ratio(img, 0.5, 0.5, 1.0, 1.0)
        self.assertGreater(float(cropped_br[:, :, 2].mean()), 240.0)
        self.assertLess(float(cropped_br[:, :, 0].mean()), 15.0)

    def test_crop_boundary_and_tiny_region(self):
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        full = app.crop_image_by_ratio(img, 0.0, 0.0, 1.0, 1.0)
        self.assertEqual(full.shape, (256, 256, 3))

        tiny = app.crop_image_by_ratio(img, 0.99, 0.99, 1.0, 1.0)
        self.assertEqual(tiny.shape, (256, 256, 3))

    def test_crop_invalid_coordinates_raise(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        for coords in (
            (0.5, 0.0, 0.5, 1.0),
            (0.7, 0.1, 0.2, 0.9),
            (0.1, 0.8, 0.9, 0.4),
            (-0.1, 0.0, 0.5, 0.5),
            (0.0, 0.0, 1.2, 0.5),
            (float("nan"), 0.0, 0.5, 0.5),
        ):
            with self.assertRaises(InvalidImageError):
                app.crop_image_by_ratio(img, *coords)

    def test_draw_crop_preview_does_not_mutate_input(self):
        img = np.full((120, 120, 3), 200, dtype=np.uint8)
        original_copy = img.copy()
        preview = app.draw_crop_preview(img, 0.2, 0.2, 0.8, 0.8)
        self.assertEqual(preview.shape, img.shape)
        self.assertEqual(preview.dtype, np.uint8)
        np.testing.assert_array_equal(img, original_copy)
        # Phần ngoài khung bị làm tối hơn phần trong khung
        self.assertLess(int(preview[5, 5, 0]), int(preview[60, 60, 0]))


class TestV2Part2AppHelpers(unittest.TestCase):
    """Kiểm thử benchmark, lọc metadata, SVM Active Learning, chỉ mục động và fallback Đợt 3."""

    def test_load_benchmark_artifacts_from_real_dir(self):
        data = app.load_benchmark_artifacts(app.BENCHMARK_DIR)
        self.assertTrue(data["exists"])
        self.assertIn("benchmark_summary.csv", data["csv_tables"])
        self.assertGreater(len(data["csv_tables"]["benchmark_summary.csv"]), 0)
        chart_names = {item[0] for item in data["charts"]}
        self.assertEqual(
            chart_names,
            {
                "benchmark_comparison.png",
                "pr_curve.png",
                "confusion_matrix_topk.png",
                "tsne_corel1k.png",
            },
        )

        with tempfile.TemporaryDirectory() as empty_dir:
            empty_data = app.load_benchmark_artifacts(Path(empty_dir))
            self.assertFalse(empty_data["exists"])
            self.assertEqual(empty_data["csv_tables"], {})
            self.assertEqual(empty_data["charts"], [])

    def test_class_filter_rerank_and_dynamic_index_on_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_file = tmp / "cbir.faiss"
            meta_file = tmp / "metadata.pkl"
            build_offline_index(
                dataset_dir=app.SAMPLE_IMAGES_DIR,
                index_path=idx_file,
                metadata_path=meta_file,
                mode="early",
            )
            indexer = FaissIndexer(dimension=FUSED_DIM)
            indexer.load_index(idx_file, meta_file)

            labels = app.get_available_labels(indexer)
            self.assertIn("red", labels)
            self.assertTrue(app.supports_rerank(indexer))

            q_vec = indexer.get_vector_by_id(indexer.metadata[0]["image_id"])
            filtered = app.search_with_indexer(
                indexer,
                q_vec,
                top_k=5,
                labels=["red"],
                rerank=True,
            )
            self.assertGreaterEqual(len(filtered), 1)
            self.assertTrue(all(item["label"] == "red" for item in filtered))

            before_count = indexer.get_total_images()
            sample_bytes = (app.SAMPLE_IMAGES_DIR / "sample_blue.png").read_bytes()
            added = app.add_image_to_dynamic_index(
                indexer=indexer,
                image_bytes=sample_bytes,
                filename="custom_blue.png",
                label="custom_ocean",
                index_path=idx_file,
                metadata_path=meta_file,
                upload_dir=tmp / "uploads",
            )
            self.assertEqual(added["label"], "custom_ocean")
            self.assertEqual(added["total_images"], before_count + 1)
            self.assertIn("custom_ocean", app.get_available_labels(indexer))

            removed = app.remove_image_from_dynamic_index(
                indexer=indexer,
                image_id=added["image_id"],
                index_path=idx_file,
                metadata_path=meta_file,
            )
            self.assertEqual(removed["removed"], 1)
            self.assertEqual(removed["total_images"], before_count)

    def test_svm_active_feedback_integration_and_safety(self):
        rng = np.random.default_rng(11)
        dim = 16
        q = np.zeros(dim, dtype=np.float32)
        q[0] = 1.0
        rel = [np.eye(dim, dtype=np.float32)[0], np.eye(dim, dtype=np.float32)[1]]
        irrel = [np.eye(dim, dtype=np.float32)[8], np.eye(dim, dtype=np.float32)[9]]
        cands = [rng.normal(size=dim).astype(np.float32) for _ in range(6)]

        out = app.run_svm_active_feedback(
            query_vector=q,
            relevant_vectors=rel,
            irrelevant_vectors=irrel,
            candidate_vectors=cands,
            top_k=4,
            n_active_samples=2,
        )
        self.assertIsNone(out["warning"])
        self.assertEqual(out["query_vector"].shape, (dim,))
        self.assertAlmostEqual(float(np.linalg.norm(out["query_vector"])), 1.0, places=4)
        self.assertEqual(len(out["active_query_indices"]), 2)

        # Chỉ có 1 phía Relevant -> vẫn an toàn và trả về cảnh báo hữu ích
        one_sided = app.run_svm_active_feedback(
            query_vector=q,
            relevant_vectors=rel,
            irrelevant_vectors=[],
            candidate_vectors=cands,
            top_k=4,
            n_active_samples=2,
        )
        self.assertIsNotNone(one_sided["warning"])
        self.assertAlmostEqual(float(np.linalg.norm(one_sided["query_vector"])), 1.0, places=4)

        # Không chọn ảnh nào -> báo InvalidFeedbackError
        with self.assertRaises(InvalidFeedbackError):
            app.run_svm_active_feedback(q, [], [])

    def test_optional_wave3_modules_graceful_fallback(self):
        dedup_ok, _, _ = app.check_dedup_availability()
        explain_ok, _, _ = app.check_explain_heatmap_availability()
        self.assertIsInstance(dedup_ok, bool)
        self.assertIsInstance(explain_ok, bool)


class TestUiV2Part2AppTest(unittest.TestCase):
    """Kiểm thử giao diện Streamlit v2.0 Phần 2 (Crop, Filter lớp, SVM Active Learning)."""

    def _run(self, at: AppTest) -> AppTest:
        at.run(timeout=TIMEOUT_S)
        self.assertFalse(at.exception, f"app.py bị crash: {[e.value for e in at.exception]}")
        return at

    def _new_app(self) -> AppTest:
        at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S)
        return self._run(at)

    def test_crop_filter_and_svm_feedback_workflow(self):
        at = self._new_app()

        # Mặc định bộ lọc lớp phải là "Tất cả" và Crop-to-Search Tắt
        filter_boxes = [s for s in at.sidebar.selectbox if s.label == "Lọc theo nhãn lớp (Metadata)"]
        self.assertEqual(len(filter_boxes), 1)
        self.assertEqual(filter_boxes[0].value, app.CLASS_FILTER_ALL)
        self.assertFalse(at.session_state["crop_enabled"])

        # Chọn ảnh mẫu -> bật Crop-to-Search -> tìm kiếm Vòng 0
        sample_select = [s for s in at.selectbox if s.label == "Hoặc chọn nhanh ảnh mẫu:"][0]
        sample_select.set_value("sample_red.png")
        self._run(at)

        crop_cb = at.checkbox(key="crop_enabled")
        crop_cb.check()
        self._run(at)
        self.assertTrue(at.session_state["crop_enabled"])

        search_btn = [b for b in at.button if b.label == "Tìm kiếm ảnh tương tự (Vòng 0)"][0]
        search_btn.click()
        self._run(at)
        results = at.session_state["search_results"]
        self.assertTrue(results)

        # Chuyển thuật toán phản hồi sang Linear SVM Active Learning (v2.0)
        algo_radios = [r for r in at.radio if r.label == "Thuật toán phản hồi tương tác"]
        self.assertEqual(len(algo_radios), 1)
        self.assertEqual(algo_radios[0].value, app.FEEDBACK_ALGO_ROCCHIO)
        algo_radios[0].set_value(app.FEEDBACK_ALGO_SVM)
        self._run(at)

        # Tích 1 ảnh Relevant + 1 ảnh Irrelevant rồi bấm cập nhật SVM
        first = results[0]
        at.checkbox(key=f"rel_r0_img{first['image_id']}_1").check()
        if len(results) >= 2:
            second = results[1]
            at.checkbox(key=f"irrel_r0_img{second['image_id']}_2").check()
        self._run(at)

        svm_btns = [b for b in at.button if b.label == "Cập nhật tìm kiếm (SVM Active Learning)"]
        self.assertTrue(svm_btns, "Phải có nút cập nhật SVM Active Learning khi chọn thuật toán SVM")
        svm_btns[0].click()
        self._run(at)

        self.assertEqual(at.session_state["feedback_round"], 1)
        self.assertTrue(at.session_state["search_results"])


class TestFastAPIServer(unittest.TestCase):
    """Kiểm thử toàn bộ endpoint FastAPI bằng TestClient trên thư mục chỉ mục tạm."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_index_dir = Path(self._tmpdir.name)
        build_offline_index(
            dataset_dir=app.SAMPLE_IMAGES_DIR,
            index_path=self.tmp_index_dir / "cbir.faiss",
            metadata_path=self.tmp_index_dir / "metadata.pkl",
            mode="early",
        )
        build_offline_index(
            dataset_dir=app.SAMPLE_IMAGES_DIR,
            index_path=self.tmp_index_dir / "cbir.faiss",
            metadata_path=self.tmp_index_dir / "metadata.pkl",
            mode="late",
        )
        self.api_app = create_app(index_dir=self.tmp_index_dir)
        self.client = TestClient(self.api_app)
        self.sample_red_bytes = (app.SAMPLE_IMAGES_DIR / "sample_red.png").read_bytes()
        self.sample_green_bytes = (app.SAMPLE_IMAGES_DIR / "sample_green.png").read_bytes()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_docs_and_health_endpoint(self):
        docs_res = self.client.get("/docs")
        self.assertEqual(docs_res.status_code, 200)

        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["is_real_index"])
        self.assertGreaterEqual(payload["total_images"], 6)
        self.assertTrue(payload["modes"]["early"]["available"])
        self.assertTrue(payload["modes"]["late"]["available"])
        self.assertFalse(payload["modes"]["clip"]["available"])

    def test_search_early_late_crop_and_class_filter(self):
        # 1. Early Fusion + Crop + Rerank
        res_early = self.client.post(
            "/search",
            files={"file": ("sample_red.png", self.sample_red_bytes, "image/png")},
            data={
                "top_k": 3,
                "mode": "early",
                "w_hsv": 0.5,
                "w_lbp": 0.25,
                "w_hog": 0.25,
                "rerank": "true",
                "x1": 0.1,
                "y1": 0.1,
                "x2": 0.9,
                "y2": 0.9,
            },
        )
        self.assertEqual(res_early.status_code, 200, res_early.text)
        body = res_early.json()
        self.assertEqual(body["mode"], "early")
        self.assertTrue(body["crop_applied"])
        self.assertGreaterEqual(body["elapsed_ms"], 0.0)
        self.assertEqual(len(body["results"]), 3)
        self.assertEqual(body["results"][0]["label"], "red")

        # 2. Early Fusion với bộ lọc class_filter
        res_filtered = self.client.post(
            "/search",
            files={"file": ("sample_red.png", self.sample_red_bytes, "image/png")},
            data={"top_k": 5, "mode": "early", "class_filter": "green"},
        )
        self.assertEqual(res_filtered.status_code, 200)
        filtered_results = res_filtered.json()["results"]
        self.assertGreaterEqual(len(filtered_results), 1)
        self.assertTrue(all(item["label"] == "green" for item in filtered_results))

        # 3. Dynamic Late Fusion
        res_late = self.client.post(
            "/search",
            files={"file": ("sample_red.png", self.sample_red_bytes, "image/png")},
            data={
                "top_k": 3,
                "mode": "late",
                "w_hsv": 0.7,
                "w_lbp": 0.15,
                "w_hog": 0.15,
            },
        )
        self.assertEqual(res_late.status_code, 200, res_late.text)
        late_body = res_late.json()
        self.assertEqual(late_body["mode"], "late")
        self.assertEqual(len(late_body["results"]), 3)
        self.assertEqual(late_body["results"][0]["label"], "red")

        # 4. Tọa độ crop không hợp lệ -> HTTP 400
        res_bad_crop = self.client.post(
            "/search",
            files={"file": ("sample_red.png", self.sample_red_bytes, "image/png")},
            data={"x1": 0.8, "y1": 0.1, "x2": 0.2, "y2": 0.9},
        )
        self.assertEqual(res_bad_crop.status_code, 400)

    def test_search_text_returns_503_when_clip_unavailable(self):
        res = self.client.post("/search/text", json={"query": "a red bus", "top_k": 5})
        self.assertEqual(res.status_code, 503)
        detail = str(res.json().get("detail", ""))
        self.assertIn("CLIP", detail)

    def test_dynamic_index_add_and_delete_endpoints(self):
        before = self.client.get("/health").json()["total_images"]

        add_res = self.client.post(
            "/index/add",
            files={"file": ("new_leaf.png", self.sample_green_bytes, "image/png")},
            data={"label": "custom_leaf"},
        )
        self.assertEqual(add_res.status_code, 200, add_res.text)
        added = add_res.json()
        self.assertEqual(added["status"], "added")
        self.assertEqual(added["label"], "custom_leaf")
        self.assertEqual(added["total_images"], before + 1)
        new_id = added["image_id"]

        # Tìm theo class_filter mới thêm
        search_new = self.client.post(
            "/search",
            files={"file": ("new_leaf.png", self.sample_green_bytes, "image/png")},
            data={"top_k": 3, "mode": "early", "class_filter": "custom_leaf"},
        )
        self.assertEqual(search_new.status_code, 200)
        self.assertEqual(search_new.json()["results"][0]["image_id"], new_id)

        # Xóa ảnh vừa thêm
        del_res = self.client.delete(f"/index/{new_id}")
        self.assertEqual(del_res.status_code, 200, del_res.text)
        deleted = del_res.json()
        self.assertEqual(deleted["status"], "deleted")
        self.assertEqual(deleted["removed"], 1)
        self.assertEqual(deleted["total_images"], before)

        # Xóa lại ID đã xóa -> 404
        del_again = self.client.delete(f"/index/{new_id}")
        self.assertEqual(del_again.status_code, 404)


class TestDockerPackagingFiles(unittest.TestCase):
    """Kiểm tra sự tồn tại và cú pháp hợp lệ của Dockerfile, docker-compose.yml và .dockerignore."""

    def test_dockerfile_valid(self):
        dockerfile = ROOT / "Dockerfile"
        self.assertTrue(dockerfile.is_file(), "Thiếu file Dockerfile ở thư mục gốc dự án")
        content = dockerfile.read_text(encoding="utf-8")
        self.assertIn("FROM python:3.11-slim", content)
        self.assertIn("libgl1", content)
        self.assertIn("libglib2.0-0", content)
        self.assertIn("requirements.txt", content)

    def test_docker_compose_valid(self):
        compose_path = ROOT / "docker-compose.yml"
        self.assertTrue(compose_path.is_file(), "Thiếu file docker-compose.yml ở thư mục gốc dự án")
        content = compose_path.read_text(encoding="utf-8")
        for token in (
            "streamlit-ui:",
            "cbir-api:",
            "streamlit run app.py --server.address 0.0.0.0 --server.port 8501",
            "uvicorn api.server:app --host 0.0.0.0 --port 8000",
            "8501:8501",
            "8000:8000",
            "./data:/app/data",
        ):
            self.assertIn(token, content, f"docker-compose.yml thiếu cấu hình: {token}")

        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(content)
            self.assertIsInstance(parsed, dict)
            self.assertIn("services", parsed)
            self.assertIn("streamlit-ui", parsed["services"])
            self.assertIn("cbir-api", parsed["services"])
        except ImportError:
            pass

    def test_dockerignore_valid(self):
        ignore_path = ROOT / ".dockerignore"
        self.assertTrue(ignore_path.is_file(), "Thiếu file .dockerignore")
        content = ignore_path.read_text(encoding="utf-8")
        for pattern in ("venv/", ".git/", "__pycache__/", "docs/", "*.pyc"):
            self.assertIn(pattern, content)


if __name__ == "__main__":
    unittest.main()
