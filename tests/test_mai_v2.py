"""Kiểm thử Đợt 2 (v2.0) của Triệu Thị Tuyết Mai - nhánh `feat/v2-deep-clip`.

Phạm vi:
- `core/features/texture.py`: `visualize_lbp`
- `core/features/shape.py`: `visualize_hog`
- `core/features/deep.py`: `is_clip_available`, `extract_clip_image_embedding`, `extract_clip_text_embedding`
"""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import FeatureExtractionError  # noqa: E402
from core.features import deep as deep_module  # noqa: E402
from core.features.shape import visualize_hog  # noqa: E402
from core.features.texture import visualize_lbp  # noqa: E402


def _checker_bgr(size: int = 128, cell: int = 8) -> np.ndarray:
    yy, xx = np.indices((size, size))
    gray = (((yy // cell) + (xx // cell)) % 2 * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _stripes_bgr(orientation: str, size: int = 128, period: int = 16) -> np.ndarray:
    yy, xx = np.indices((size, size))
    axis = yy if orientation == "horizontal" else xx
    gray = (((axis // (period // 2)) % 2) * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _build_mock_dl_modules():
    """Tạo bộ module giả lập tối thiểu cho torch, open_clip và PIL.Image."""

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

    class _FakeModel:
        def eval(self):
            return self

        def encode_image(self, tensor: _FakeTensor):
            return _FakeTensor(np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32))

        def encode_text(self, tokens: _FakeTensor):
            return _FakeTensor(np.array([[0.0, 0.0, 5.0, 12.0]], dtype=np.float32))

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: _FakeNoGrad(),
    )

    create_calls = {"count": 0}

    def _create_model_and_transforms(model_name, pretrained=None, device="cpu"):
        create_calls["count"] += 1
        return _FakeModel(), None, lambda img: _FakeTensor(np.zeros((3, 224, 224), dtype=np.float32))

    def _get_tokenizer(model_name):
        return lambda texts: _FakeTensor(np.ones((len(texts), 77), dtype=np.float32))

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=_create_model_and_transforms,
        get_tokenizer=_get_tokenizer,
    )
    fake_pil_image = types.SimpleNamespace(fromarray=lambda arr: arr)
    return fake_torch, fake_open_clip, fake_pil_image, create_calls


class TestVisualizeLbpAndHog(unittest.TestCase):
    def test_visualize_lbp_returns_rgb_uint8_hwc3(self):
        img = _checker_bgr(128)
        vis = visualize_lbp(img)
        self.assertIsInstance(vis, np.ndarray)
        self.assertEqual(vis.dtype, np.uint8)
        self.assertEqual(vis.shape, (128, 128, 3))

    def test_visualize_lbp_differs_from_flat_and_validates(self):
        flat = np.full((128, 128, 3), 120, dtype=np.uint8)
        checker = _checker_bgr(128)
        self.assertFalse(np.array_equal(visualize_lbp(flat), visualize_lbp(checker)))
        with self.assertRaises(FeatureExtractionError):
            visualize_lbp(np.zeros((64, 64), dtype=np.uint8))

    def test_visualize_hog_returns_rgb_uint8_hwc3(self):
        img = _stripes_bgr("horizontal", 128)
        vis = visualize_hog(img)
        self.assertIsInstance(vis, np.ndarray)
        self.assertEqual(vis.dtype, np.uint8)
        self.assertEqual(vis.shape, (128, 128, 3))

    def test_visualize_hog_differs_by_orientation_and_validates(self):
        h_vis = visualize_hog(_stripes_bgr("horizontal", 128))
        v_vis = visualize_hog(_stripes_bgr("vertical", 128))
        self.assertFalse(np.array_equal(h_vis, v_vis))
        with self.assertRaises(FeatureExtractionError):
            visualize_hog(np.zeros((64, 64), dtype=np.uint8))


class TestDeepClipModule(unittest.TestCase):
    def setUp(self):
        deep_module.clear_clip_cache()

    def tearDown(self):
        deep_module.clear_clip_cache()

    def test_import_safe_without_torch_loaded(self):
        reloaded = importlib.reload(deep_module)
        self.assertTrue(hasattr(reloaded, "is_clip_available"))
        self.assertTrue(hasattr(reloaded, "extract_clip_image_embedding"))
        self.assertTrue(hasattr(reloaded, "extract_clip_text_embedding"))

    def test_is_clip_available_returns_bool_and_handles_missing(self):
        avail = deep_module.is_clip_available()
        self.assertIsInstance(avail, bool)

        with mock.patch("core.features.deep.importlib.util.find_spec", return_value=None):
            self.assertFalse(deep_module.is_clip_available())

        with mock.patch("core.features.deep.importlib.util.find_spec", return_value=object()):
            self.assertTrue(deep_module.is_clip_available())

    def test_extract_raises_runtime_error_with_hint_when_dl_missing(self):
        img = _checker_bgr(64)
        with mock.patch(
            "core.features.deep.importlib.import_module",
            side_effect=ImportError("No module named 'torch'"),
        ):
            with self.assertRaises(RuntimeError) as img_ctx:
                deep_module.extract_clip_image_embedding(img)
            self.assertIn("requirements-dl.txt", str(img_ctx.exception))

            with self.assertRaises(RuntimeError) as txt_ctx:
                deep_module.extract_clip_text_embedding("a red bus")
            self.assertIn("requirements-dl.txt", str(txt_ctx.exception))

    def test_extract_text_validates_empty_string(self):
        for bad_text in ("", "   ", "\t\n", None):
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(ValueError):
                    deep_module.extract_clip_text_embedding(bad_text)  # type: ignore[arg-type]

    def test_extract_image_and_text_with_mock_and_model_caching(self):
        fake_torch, fake_open_clip, fake_pil_image, create_calls = _build_mock_dl_modules()
        module_map = {
            "torch": fake_torch,
            "open_clip": fake_open_clip,
            "PIL.Image": fake_pil_image,
        }

        def _fake_import(name: str):
            if name in module_map:
                return module_map[name]
            raise ImportError(name)

        with mock.patch("core.features.deep.importlib.import_module", side_effect=_fake_import):
            img_vec1 = deep_module.extract_clip_image_embedding(_checker_bgr(64))
            img_vec2 = deep_module.extract_clip_image_embedding(_checker_bgr(64))
            txt_vec = deep_module.extract_clip_text_embedding("a photo of a cat")

        # Kiểm tra cache mô hình: chỉ khởi tạo đúng 1 lần cho cả 3 lần gọi
        self.assertEqual(create_calls["count"], 1)

        for vec in (img_vec1, img_vec2, txt_vec):
            self.assertIsInstance(vec, np.ndarray)
            self.assertEqual(vec.ndim, 1)
            self.assertEqual(vec.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)

        np.testing.assert_allclose(img_vec1, np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(txt_vec, np.array([0.0, 0.0, 5.0 / 13.0, 12.0 / 13.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
