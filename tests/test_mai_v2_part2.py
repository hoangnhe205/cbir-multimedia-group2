"""Kiểm thử Đợt 3 (v2.0 Phần 2) của Triệu Thị Tuyết Mai - nhánh `feat/v2-dinov2-heatmap`.

Phạm vi:
- `core/features/deep.py`: `is_dinov2_available`, `extract_dinov2_embedding`,
  `extract_composed_query_embedding`
- `core/features/explain.py`: `generate_similarity_heatmap`, `overlay_heatmap`,
  `explain_match_visual`
"""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import deep as deep_module  # noqa: E402
from core.features.explain import (  # noqa: E402
    explain_match_visual,
    generate_similarity_heatmap,
    overlay_heatmap,
)


def _sample_bgr(height: int = 96, width: int = 128) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (width // 2, height // 2), (20, 180, 240), -1)
    cv2.circle(img, (width * 3 // 4, height * 3 // 4), min(height, width) // 5, (220, 60, 40), -1)
    return img


def _build_mock_dinov2_modules():
    class _FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int):
            return _FakeTensor(np.expand_dims(self.arr, axis=dim))

        def to(self, device: str):
            return self

        def squeeze(self, dim: int):
            return _FakeTensor(np.squeeze(self.arr, axis=dim))

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class _FakeDinoModel:
        def to(self, device: str):
            return self

        def eval(self):
            return self

        def __call__(self, tensor: _FakeTensor):
            return _FakeTensor(np.array([[3.0, 0.0, 4.0, 0.0]], dtype=np.float32))

    create_calls = {"count": 0}

    def _create_model(model_name, pretrained=True, num_classes=0):
        create_calls["count"] += 1
        return _FakeDinoModel()

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: _FakeNoGrad(),
    )
    fake_timm = types.SimpleNamespace(
        create_model=_create_model,
        data=types.SimpleNamespace(
            resolve_model_data_config=lambda model: {},
            create_transform=lambda **kwargs: (lambda img: _FakeTensor(np.zeros((3, 224, 224), dtype=np.float32))),
        ),
    )
    fake_pil_image = types.SimpleNamespace(fromarray=lambda arr: arr)
    return fake_torch, fake_timm, fake_pil_image, create_calls


class TestDeepDinov2AndComposed(unittest.TestCase):
    def setUp(self):
        deep_module.clear_clip_cache()
        deep_module.clear_dinov2_cache()

    def tearDown(self):
        deep_module.clear_clip_cache()
        deep_module.clear_dinov2_cache()

    def test_import_safe_and_is_dinov2_available_returns_bool(self):
        reloaded = importlib.reload(deep_module)
        self.assertTrue(hasattr(reloaded, "is_dinov2_available"))
        self.assertTrue(hasattr(reloaded, "extract_dinov2_embedding"))
        self.assertTrue(hasattr(reloaded, "extract_composed_query_embedding"))

        avail = reloaded.is_dinov2_available()
        self.assertIsInstance(avail, bool)

        with mock.patch("core.features.deep.importlib.util.find_spec", return_value=None):
            self.assertFalse(reloaded.is_dinov2_available())

        with mock.patch("core.features.deep.importlib.util.find_spec", return_value=object()):
            self.assertTrue(reloaded.is_dinov2_available())

    def test_dinov2_raises_runtime_error_when_dl_missing(self):
        with mock.patch(
            "core.features.deep.importlib.import_module",
            side_effect=ImportError("No module named 'timm'"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                deep_module.extract_dinov2_embedding(_sample_bgr())
            self.assertIn("requirements-dl.txt", str(ctx.exception))

    def test_dinov2_extract_with_mock_and_cache(self):
        fake_torch, fake_timm, fake_pil, create_calls = _build_mock_dinov2_modules()
        module_map = {
            "torch": fake_torch,
            "timm": fake_timm,
            "PIL.Image": fake_pil,
        }

        with mock.patch(
            "core.features.deep.importlib.import_module",
            side_effect=lambda name: module_map[name],
        ):
            vec1 = deep_module.extract_dinov2_embedding(_sample_bgr())
            vec2 = deep_module.extract_dinov2_embedding(_sample_bgr(64, 64))

        self.assertEqual(create_calls["count"], 1)
        for vec in (vec1, vec2):
            self.assertIsInstance(vec, np.ndarray)
            self.assertEqual(vec.ndim, 1)
            self.assertEqual(vec.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)
        np.testing.assert_allclose(vec1, np.array([0.6, 0.0, 0.8, 0.0], dtype=np.float32))

    def test_composed_query_alpha_formula_and_normalization(self):
        v_img = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v_txt = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        img = _sample_bgr()

        with (
            mock.patch("core.features.deep.extract_clip_image_embedding", return_value=v_img),
            mock.patch("core.features.deep.extract_clip_text_embedding", return_value=v_txt),
        ):
            out_0 = deep_module.extract_composed_query_embedding(img, "change color", alpha=0.0)
            out_1 = deep_module.extract_composed_query_embedding(img, "change color", alpha=1.0)
            out_half = deep_module.extract_composed_query_embedding(img, "change color", alpha=0.5)

        for out in (out_0, out_1, out_half):
            self.assertIsInstance(out, np.ndarray)
            self.assertEqual(out.ndim, 1)
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(out), 1.0, atol=1e-5)

        np.testing.assert_allclose(out_0, v_img, atol=1e-5)
        np.testing.assert_allclose(out_1, v_txt, atol=1e-5)
        expected_half = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(out_half, expected_half, atol=1e-5)

    def test_composed_query_zero_norm_safe_and_validation(self):
        img = _sample_bgr()
        for bad_alpha in (-0.1, 1.01, True, float("nan")):
            with self.subTest(bad_alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    deep_module.extract_composed_query_embedding(img, "red car", alpha=bad_alpha)

        for bad_text in ("", "   ", "\n\t", None):
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(ValueError):
                    deep_module.extract_composed_query_embedding(img, bad_text, alpha=0.5)  # type: ignore[arg-type]

        v_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v_neg = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        with (
            mock.patch("core.features.deep.extract_clip_image_embedding", return_value=v_pos),
            mock.patch("core.features.deep.extract_clip_text_embedding", return_value=v_neg),
        ):
            out = deep_module.extract_composed_query_embedding(img, "opposite", alpha=0.5)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))


class TestExplainHeatmapModule(unittest.TestCase):
    def test_generate_similarity_heatmap_shape_dtype_range(self):
        query = _sample_bgr(80, 100)
        candidate = _sample_bgr(110, 150)
        heatmap = generate_similarity_heatmap(query, candidate, grid_size=8)

        self.assertIsInstance(heatmap, np.ndarray)
        self.assertEqual(heatmap.ndim, 2)
        self.assertEqual(heatmap.shape, (110, 150))
        self.assertEqual(heatmap.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(heatmap)))
        self.assertGreaterEqual(float(np.min(heatmap)), 0.0)
        self.assertLessEqual(float(np.max(heatmap)), 1.0)

    def test_generate_similarity_heatmap_validation(self):
        img = _sample_bgr(64, 64)
        with self.assertRaises(ValueError):
            generate_similarity_heatmap(img, img, grid_size=1)
        with self.assertRaises(ValueError):
            generate_similarity_heatmap(np.zeros((64, 64), dtype=np.uint8), img, grid_size=4)

    def test_overlay_heatmap_and_explain_match_visual_rgb_uint8(self):
        query = _sample_bgr(96, 96)
        candidate = _sample_bgr(100, 140)
        heatmap = generate_similarity_heatmap(query, candidate, grid_size=6)
        overlaid = overlay_heatmap(candidate, heatmap, alpha=0.45)
        visual = explain_match_visual(query, candidate, grid_size=6, alpha=0.45)

        for out in (overlaid, visual):
            self.assertIsInstance(out, np.ndarray)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.shape, (100, 140, 3))
        np.testing.assert_array_equal(overlaid, visual)

    def test_overlay_heatmap_validates_inputs(self):
        candidate = _sample_bgr(64, 80)
        wrong_heat = np.zeros((32, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            overlay_heatmap(candidate, wrong_heat, alpha=0.45)
        with self.assertRaises(ValueError):
            overlay_heatmap(candidate, np.zeros((64, 80), dtype=np.float32), alpha=1.5)


if __name__ == "__main__":
    unittest.main()
