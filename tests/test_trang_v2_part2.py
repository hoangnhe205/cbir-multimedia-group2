import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.dedup import (
    compute_dhash,
    compute_phash,
    find_duplicates,
    hamming_distance,
    is_duplicate,
)
from core.image_utils import extract_foreground, is_rembg_available


class TestTrangV2Part2(unittest.TestCase):
    def test_is_rembg_available_returns_bool(self):
        self.assertIsInstance(is_rembg_available(), bool)

    def test_extract_foreground_center_object(self):
        img = np.full((128, 128, 3), 20, dtype=np.uint8)
        cv2.circle(img, (64, 64), 28, (0, 200, 255), -1)

        out = extract_foreground(img, method="grabcut", crop_tight=True, padding=6)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.ndim, 3)
        self.assertEqual(out.shape[2], 3)
        self.assertGreater(out.shape[0], 0)
        self.assertGreater(out.shape[1], 0)
        self.assertLessEqual(out.shape[0], 128)
        self.assertLessEqual(out.shape[1], 128)

    def test_extract_foreground_monochrome_no_crash(self):
        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        out = extract_foreground(flat, method="grabcut", crop_tight=True)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (64, 64, 3))

    def test_extract_foreground_invalid_method_raises(self):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            extract_foreground(img, method="invalid_method")

    def test_dhash_and_phash_similarity_and_difference(self):
        rng = np.random.default_rng(42)
        base = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.rectangle(base, (20, 20), (100, 100), (200, 120, 40), -1)
        cv2.circle(base, (64, 64), 20, (255, 255, 255), -1)

        bright = np.clip(base.astype(np.int16) + 15, 0, 255).astype(np.uint8)
        resized = cv2.resize(base, (96, 96), interpolation=cv2.INTER_AREA)

        different = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

        for fn, method in [(compute_dhash, "dhash"), (compute_phash, "phash")]:
            h_base = fn(base)
            h_bright = fn(bright)
            h_resized = fn(resized)
            h_diff = fn(different)

            self.assertIsInstance(h_base, int)
            self.assertLessEqual(hamming_distance(h_base, h_bright), 5)
            self.assertLessEqual(hamming_distance(h_base, h_resized), 5)
            self.assertGreater(hamming_distance(h_base, h_diff), 5)
            self.assertTrue(is_duplicate(base, bright, threshold=5, method=method))
            self.assertFalse(is_duplicate(base, different, threshold=5, method=method))

    def test_find_duplicates_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img1 = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.rectangle(img1, (15, 15), (85, 85), (50, 180, 220), -1)
            img1_copy = np.clip(img1.astype(np.int16) + 8, 0, 255).astype(np.uint8)

            rng = np.random.default_rng(7)
            img_other = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)

            p1 = str(tmp / "a.png")
            p2 = str(tmp / "b.png")
            p3 = str(tmp / "c.png")
            p_bad = str(tmp / "missing.png")

            cv2.imwrite(p1, img1)
            cv2.imwrite(p2, img1_copy)
            cv2.imwrite(p3, img_other)

            dups = find_duplicates([p1, p2, p3, p_bad], threshold=5, method="dhash")
            self.assertEqual(len(dups), 1)
            self.assertEqual({dups[0]["path_a"], dups[0]["path_b"]}, {p1, p2})
            self.assertLessEqual(dups[0]["distance"], 5)
            self.assertEqual(dups[0]["method"], "dhash")


if __name__ == "__main__":
    unittest.main()
