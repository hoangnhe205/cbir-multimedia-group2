"""Kiểm thử PR của Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.

Phạm vi: `core/image_utils.py` (validate_image_file, load_and_preprocess_image, l2_normalize)
và `core/features/color.py` (extract_hsv_histogram).

Đối chiếu: README Mục 3.3 (quy ước dữ liệu), 3.4 (API Contract), 3.5 (mã lỗi), BR01, BR02.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import (  # noqa: E402
    FeatureExtractionError,
    ImageSizeLimitError,
    InvalidImageError,
)
from core.features.color import extract_hsv_histogram  # noqa: E402
from core.image_utils import (  # noqa: E402
    l2_normalize,
    load_and_preprocess_image,
    validate_image_file,
)

SAMPLE_DIR = ROOT / "data" / "sample_images"
SAMPLE_PNGS = sorted(SAMPLE_DIR.glob("*.png"))
ELEVEN_MB = 11 * 1024 * 1024  # > 10MB theo BR02 (dư biên để không phụ thuộc MB/MiB)


# --------------------------------------------------------------------------- #
# Tiện ích dùng chung
# --------------------------------------------------------------------------- #
def _image_bytes(mode: str = "RGB", fmt: str = "PNG", size=(64, 48), color=None) -> bytes:
    """Sinh bytes ảnh hợp lệ trong bộ nhớ (không ghi ra repo)."""
    if color is None:
        color = {"RGB": (255, 0, 0), "L": 128, "RGBA": (255, 0, 0, 128)}[mode]
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format=fmt)
    return buf.getvalue()


def _load_rgb_256(path: Path) -> np.ndarray:
    """Đọc ảnh bằng Pillow trực tiếp (độc lập với load_and_preprocess_image đang là mock)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.uint8)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


class _CBIRAssertions(unittest.TestCase):
    def assertRaisesCode(self, exc_cls, code, func, *args, **kwargs):
        with self.assertRaises(exc_cls) as ctx:
            func(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def assertUnitVector(self, vec, dim=None):
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.ndim, 1)
        if dim is not None:
            self.assertEqual(vec.shape, (dim,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vec)), "Vector chứa NaN/Inf")
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)


class _TempDirTestCase(_CBIRAssertions):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


# --------------------------------------------------------------------------- #
# validate_image_file
# --------------------------------------------------------------------------- #
class TestValidateImageFile(_TempDirTestCase):
    def test_sample_pngs_are_valid(self):
        self.assertTrue(SAMPLE_PNGS, "Không tìm thấy ảnh mẫu trong data/sample_images/")
        for path in SAMPLE_PNGS:
            with self.subTest(file=path.name):
                self.assertTrue(validate_image_file(path))
                self.assertTrue(validate_image_file(str(path)))

    def test_uppercase_extensions_are_valid(self):
        jpg_path = self.tmp / "photo.JPG"
        png_path = self.tmp / "photo.PNG"
        jpg_path.write_bytes(_image_bytes(fmt="JPEG"))
        png_path.write_bytes(_image_bytes(fmt="PNG"))
        for path in (jpg_path, png_path):
            with self.subTest(file=path.name):
                self.assertTrue(validate_image_file(path))
                self.assertTrue(validate_image_file(path.read_bytes(), filename=path.name))

    def test_missing_file_raises_invalid_image(self):
        missing = self.tmp / "khong_ton_tai.png"
        self.assertRaisesCode(InvalidImageError, "ERR_INVALID_IMAGE", validate_image_file, missing)

    def test_txt_file_path_raises_invalid_image(self):
        txt = self.tmp / "wrong_format.txt"
        txt.write_text("day khong phai anh", encoding="utf-8")
        self.assertRaisesCode(InvalidImageError, "ERR_INVALID_IMAGE", validate_image_file, txt)

    def test_gif_file_path_raises_invalid_image(self):
        gif = self.tmp / "animated.gif"
        gif.write_bytes(_image_bytes(mode="RGB", fmt="GIF"))
        self.assertRaisesCode(InvalidImageError, "ERR_INVALID_IMAGE", validate_image_file, gif)

    def test_unsupported_extension_bytes_with_filename_raises(self):
        for name in ("note.txt", "anim.gif"):
            with self.subTest(filename=name):
                self.assertRaisesCode(
                    InvalidImageError,
                    "ERR_INVALID_IMAGE",
                    validate_image_file,
                    b"GIF89a-or-text-data",
                    filename=name,
                )

    def test_corrupt_bytes_raise_invalid_image(self):
        corrupt = b"\xff\xd8\xff\xe0" + b"khong phai du lieu JPEG hop le" * 50
        self.assertRaisesCode(
            InvalidImageError, "ERR_INVALID_IMAGE", validate_image_file, corrupt, filename="corrupt.jpg"
        )

    def test_corrupt_file_path_raises_invalid_image(self):
        corrupt = self.tmp / "corrupt_image.jpg"
        corrupt.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00garbage" * 100)
        self.assertRaisesCode(InvalidImageError, "ERR_INVALID_IMAGE", validate_image_file, corrupt)

    def test_oversize_bytes_raise_image_too_large(self):
        # PNG hợp lệ + đệm dữ liệu sau IEND để vượt 10MB -> chỉ vi phạm BR02 (dung lượng).
        payload = _image_bytes(fmt="PNG")
        payload += b"\x00" * (ELEVEN_MB - len(payload))
        self.assertGreater(len(payload), 10 * 1024 * 1024)
        self.assertRaisesCode(
            ImageSizeLimitError, "ERR_IMAGE_TOO_LARGE", validate_image_file, payload, filename="big.png"
        )


# --------------------------------------------------------------------------- #
# load_and_preprocess_image
# --------------------------------------------------------------------------- #
class TestLoadAndPreprocessImage(_TempDirTestCase):
    def _assert_standard_image(self, img):
        self.assertIsInstance(img, np.ndarray)
        self.assertEqual(img.shape, (256, 256, 3))
        self.assertEqual(img.dtype, np.uint8)

    def test_rgb_grayscale_rgba_return_256x256x3_uint8(self):
        for mode in ("RGB", "L", "RGBA"):
            data = _image_bytes(mode=mode, fmt="PNG", size=(120, 80))
            path = self.tmp / f"img_{mode}.png"
            path.write_bytes(data)
            with self.subTest(mode=mode, source="bytes"):
                self._assert_standard_image(load_and_preprocess_image(data, filename=path.name))
            with self.subTest(mode=mode, source="path"):
                self._assert_standard_image(load_and_preprocess_image(path))

    def test_preserves_color_content(self):
        """[Bổ sung] Ảnh đỏ thuần sau tiền xử lý vẫn phải là màu đỏ (phát hiện bản mock trả ảnh đen)."""
        data = _image_bytes(mode="RGB", fmt="PNG", color=(255, 0, 0))
        img = load_and_preprocess_image(data, filename="red.png").astype(np.float32)
        self.assertGreater(img[..., 0].mean(), 200.0)
        self.assertLess(img[..., 1].mean(), 50.0)
        self.assertLess(img[..., 2].mean(), 50.0)


# --------------------------------------------------------------------------- #
# l2_normalize
# --------------------------------------------------------------------------- #
class TestL2Normalize(_CBIRAssertions):
    def test_nonzero_vector_is_unit_float32_1d(self):
        out = l2_normalize(np.array([3.0, 4.0], dtype=np.float64))
        self.assertUnitVector(out, dim=2)
        np.testing.assert_allclose(out, [0.6, 0.8], atol=1e-6)

        rng = np.random.default_rng(0)
        out = l2_normalize(rng.normal(size=2302))
        self.assertUnitVector(out, dim=2302)

    def test_zero_vector_has_no_nan_or_inf(self):
        out = l2_normalize(np.zeros(512, dtype=np.float32))
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertFalse(np.any(np.isnan(out)))


# --------------------------------------------------------------------------- #
# extract_hsv_histogram
# --------------------------------------------------------------------------- #
class TestExtractHsvHistogram(_CBIRAssertions):
    @classmethod
    def setUpClass(cls):
        cls.red = _load_rgb_256(SAMPLE_DIR / "sample_red.png")
        cls.blue = _load_rgb_256(SAMPLE_DIR / "sample_blue.png")

    def test_output_shape_dtype_and_l2(self):
        vec = extract_hsv_histogram(self.red)
        self.assertUnitVector(vec, dim=512)

    def test_is_deterministic(self):
        v1 = extract_hsv_histogram(self.red)
        v2 = extract_hsv_histogram(self.red.copy())
        np.testing.assert_array_equal(v1, v2)

    def test_red_and_blue_give_different_vectors(self):
        v_red = extract_hsv_histogram(self.red)
        v_blue = extract_hsv_histogram(self.blue)
        self.assertLess(_cosine(v_red, v_blue), 0.99, "Ảnh đỏ và ảnh xanh cho vector HSV gần như trùng nhau")

    def test_wrong_ndim_raises_feature_extraction(self):
        for bad in (np.zeros((256, 256), dtype=np.uint8), np.zeros(256 * 256 * 3, dtype=np.uint8)):
            with self.subTest(shape=bad.shape):
                self.assertRaisesCode(
                    FeatureExtractionError, "ERR_FEATURE_EXTRACTION", extract_hsv_histogram, bad
                )

    def test_wrong_channel_count_raises_feature_extraction(self):
        for channels in (1, 4):
            bad = np.zeros((256, 256, channels), dtype=np.uint8)
            with self.subTest(shape=bad.shape):
                self.assertRaisesCode(
                    FeatureExtractionError, "ERR_FEATURE_EXTRACTION", extract_hsv_histogram, bad
                )


if __name__ == "__main__":
    unittest.main()
