"""Unit tests v2.0 cho phần việc của Dương Quỳnh Trang (letterbox & HSV visualization)."""

import io
import unittest

import numpy as np
from PIL import Image

from core.errors import FeatureExtractionError
from core.features.color import visualize_hsv_histogram
from core.image_utils import letterbox_resize, load_and_preprocess_image


class TestLetterboxResize(unittest.TestCase):
    def test_letterbox_preserves_output_size_and_pad_color(self):
        # Ảnh 3:2 (200x300) -> scale về 256x171, pad trên/dưới
        img = np.full((200, 300, 3), 255, dtype=np.uint8)
        pad_color = (10, 20, 30)
        out = letterbox_resize(img, size=(256, 256), pad_color=pad_color)

        self.assertEqual(out.shape, (256, 256, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Hàng đầu tiên phải là màu padding
        np.testing.assert_array_equal(out[0, 0], np.array(pad_color, dtype=np.uint8))
        # Điểm giữa ảnh phải là màu trắng (255, 255, 255)
        np.testing.assert_array_equal(out[128, 128], np.array([255, 255, 255], dtype=np.uint8))

    def test_load_and_preprocess_modes(self):
        buf = io.BytesIO()
        Image.new("RGB", (300, 200), color=(200, 100, 50)).save(buf, format="PNG")
        img_bytes = buf.getvalue()

        # Mặc định mode='stretch'
        out_stretch = load_and_preprocess_image(img_bytes, filename="test.png")
        self.assertEqual(out_stretch.shape, (256, 256, 3))
        self.assertEqual(out_stretch.dtype, np.uint8)

        # mode='letterbox' có viền đen ở hàng đầu
        out_lb = load_and_preprocess_image(img_bytes, filename="test.png", mode="letterbox")
        self.assertEqual(out_lb.shape, (256, 256, 3))
        np.testing.assert_array_equal(out_lb[0, 0], np.array([0, 0, 0], dtype=np.uint8))

        # mode không hợp lệ phải raise ValueError
        with self.assertRaises(ValueError):
            load_and_preprocess_image(img_bytes, filename="test.png", mode="invalid_mode")


class TestVisualizeHsvHistogram(unittest.TestCase):
    def test_visualize_hsv_histogram_output_format(self):
        img_bgr = np.zeros((128, 128, 3), dtype=np.uint8)
        img_bgr[:, :64] = (0, 0, 255)  # Đỏ (BGR)
        img_bgr[:, 64:] = (255, 0, 0)  # Xanh dương (BGR)

        vis = visualize_hsv_histogram(img_bgr)
        self.assertIsInstance(vis, np.ndarray)
        self.assertEqual(vis.dtype, np.uint8)
        self.assertEqual(vis.ndim, 3)
        self.assertEqual(vis.shape[2], 3)
        self.assertGreater(vis.shape[0], 0)
        self.assertGreater(vis.shape[1], 0)

    def test_visualize_hsv_histogram_invalid_input_raises(self):
        with self.assertRaises(FeatureExtractionError):
            visualize_hsv_histogram(np.zeros((64, 64), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
