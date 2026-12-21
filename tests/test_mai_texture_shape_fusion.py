"""Kiểm thử PR của Triệu Thị Tuyết Mai (2351160535) - nhánh `feature/texture-shape-fusion`.

Phạm vi: `core/features/texture.py` (LBP), `core/features/shape.py` (HOG),
`core/features/fusion.py` (validate_weights, fuse_features, extract_all_features).

Đối chiếu: README Mục 3.3, 3.4, 3.5 và BR03 (trọng số hợp lệ), BR06 (2302 chiều, float32, L2).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import FeatureExtractionError, InvalidWeightError  # noqa: E402
from core.features.fusion import (  # noqa: E402
    extract_all_features,
    fuse_features,
    validate_weights,
)
from core.features.shape import extract_hog_features  # noqa: E402
from core.features.texture import extract_lbp_features  # noqa: E402

COLOR_DIM, TEXTURE_DIM, SHAPE_DIM, FUSED_DIM = 512, 26, 1764, 2302


# --------------------------------------------------------------------------- #
# Ảnh tổng hợp (sinh trong bộ nhớ, không cần file)
# --------------------------------------------------------------------------- #
def _flat_image(value: int = 128) -> np.ndarray:
    return np.full((256, 256, 3), value, dtype=np.uint8)


def _checker_image(cell: int = 8) -> np.ndarray:
    yy, xx = np.indices((256, 256))
    gray = (((yy // cell) + (xx // cell)) % 2 * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _stripes(orientation: str, period: int = 16) -> np.ndarray:
    yy, xx = np.indices((256, 256))
    axis = yy if orientation == "horizontal" else xx
    gray = (((axis // (period // 2)) % 2) * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _random_unit(dim: int, seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).random(dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


class _CBIRAssertions(unittest.TestCase):
    def assertRaisesCode(self, exc_cls, code, func, *args, **kwargs):
        with self.assertRaises(exc_cls) as ctx:
            func(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def assertUnitVector(self, vec, dim):
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (dim,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vec)), "Vector chứa NaN/Inf")
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    def assertVectorsDiffer(self, a, b, msg):
        self.assertFalse(np.allclose(a, b, atol=1e-4), msg)


# --------------------------------------------------------------------------- #
# extract_lbp_features
# --------------------------------------------------------------------------- #
class TestExtractLbpFeatures(_CBIRAssertions):
    def test_output_shape_dtype_l2_finite(self):
        self.assertUnitVector(extract_lbp_features(_checker_image()), TEXTURE_DIM)

    def test_flat_vs_checker_differ(self):
        self.assertVectorsDiffer(
            extract_lbp_features(_flat_image()),
            extract_lbp_features(_checker_image()),
            "LBP của ảnh phẳng và ảnh caro không được trùng nhau",
        )

    def test_wrong_shape_raises_feature_extraction(self):
        for bad in (np.zeros((256, 256), dtype=np.uint8), np.zeros(1000, dtype=np.uint8)):
            with self.subTest(shape=bad.shape):
                self.assertRaisesCode(
                    FeatureExtractionError, "ERR_FEATURE_EXTRACTION", extract_lbp_features, bad
                )


# --------------------------------------------------------------------------- #
# extract_hog_features
# --------------------------------------------------------------------------- #
class TestExtractHogFeatures(_CBIRAssertions):
    def test_output_shape_dtype_l2_finite(self):
        self.assertUnitVector(extract_hog_features(_stripes("horizontal")), SHAPE_DIM)

    def test_horizontal_vs_vertical_stripes_differ(self):
        self.assertVectorsDiffer(
            extract_hog_features(_stripes("horizontal")),
            extract_hog_features(_stripes("vertical")),
            "HOG của sọc ngang và sọc dọc không được trùng nhau",
        )

    def test_wrong_shape_raises_feature_extraction(self):
        for bad in (np.zeros((256, 256), dtype=np.uint8), np.zeros(1000, dtype=np.uint8)):
            with self.subTest(shape=bad.shape):
                self.assertRaisesCode(
                    FeatureExtractionError, "ERR_FEATURE_EXTRACTION", extract_hog_features, bad
                )


# --------------------------------------------------------------------------- #
# validate_weights (BR03)
# --------------------------------------------------------------------------- #
class TestValidateWeights(_CBIRAssertions):
    def test_default_weights_sum_to_one(self):
        out = validate_weights((0.4, 0.3, 0.3))
        self.assertEqual(len(out), 3)
        self.assertAlmostEqual(sum(out), 1.0, places=6)
        np.testing.assert_allclose(out, (0.4, 0.3, 0.3), atol=1e-6)

    def test_weights_are_normalized(self):
        np.testing.assert_allclose(validate_weights((2.0, 1.0, 1.0)), (0.5, 0.25, 0.25), atol=1e-6)

    def test_invalid_weights_raise(self):
        for bad in ((0, 0, 0), (-0.1, 0.5, 0.6)):
            with self.subTest(weights=bad):
                self.assertRaisesCode(InvalidWeightError, "ERR_INVALID_WEIGHT", validate_weights, bad)


# --------------------------------------------------------------------------- #
# fuse_features
# --------------------------------------------------------------------------- #
class TestFuseFeatures(_CBIRAssertions):
    def setUp(self):
        self.color = _random_unit(COLOR_DIM, 1)
        self.texture = _random_unit(TEXTURE_DIM, 2)
        self.shape = _random_unit(SHAPE_DIM, 3)

    def test_output_shape_dtype_l2(self):
        fused = fuse_features(self.color, self.texture, self.shape, weights=(0.4, 0.3, 0.3))
        self.assertUnitVector(fused, FUSED_DIM)

    def test_dimension_mismatch_raises_feature_extraction(self):
        cases = {
            "color_500": (_random_unit(500, 4), self.texture, self.shape),
            "texture_10": (self.color, _random_unit(10, 5), self.shape),
            "shape_1000": (self.color, self.texture, _random_unit(1000, 6)),
        }
        for name, (c, t, s) in cases.items():
            with self.subTest(case=name):
                self.assertRaisesCode(
                    FeatureExtractionError, "ERR_FEATURE_EXTRACTION", fuse_features, c, t, s
                )

    def test_invalid_weights_raise(self):
        for bad in ((0, 0, 0), (-0.1, 0.5, 0.6)):
            with self.subTest(weights=bad):
                self.assertRaisesCode(
                    InvalidWeightError,
                    "ERR_INVALID_WEIGHT",
                    fuse_features,
                    self.color,
                    self.texture,
                    self.shape,
                    weights=bad,
                )

    def test_weights_change_fused_vector(self):
        """[Bổ sung] Đổi trọng số phải làm thay đổi vector ghép (phát hiện bản mock bỏ qua trọng số)."""
        a = fuse_features(self.color, self.texture, self.shape, weights=(0.8, 0.1, 0.1))
        b = fuse_features(self.color, self.texture, self.shape, weights=(0.1, 0.1, 0.8))
        self.assertVectorsDiffer(a, b, "Vector ghép không thay đổi khi đổi trọng số")


# --------------------------------------------------------------------------- #
# extract_all_features
# --------------------------------------------------------------------------- #
class TestExtractAllFeatures(_CBIRAssertions):
    def test_output_shape_dtype_l2(self):
        self.assertUnitVector(extract_all_features(_checker_image(), weights=(0.4, 0.3, 0.3)), FUSED_DIM)

    def test_zero_weights_raise(self):
        self.assertRaisesCode(
            InvalidWeightError, "ERR_INVALID_WEIGHT", extract_all_features, _checker_image(), weights=(0, 0, 0)
        )


if __name__ == "__main__":
    unittest.main()
