"""Kiểm thử PR của Bùi Ngọc Tùng Sơn (2351160546) - nhánh `feature/feedback-eval`.

Phạm vi: `core/feedback/rocchio.py` (rocchio_update) và `evaluation/metrics.py`
(precision_at_k, recall_at_k, average_precision, mean_average_precision, evaluate_feedback_rounds).

Đối chiếu: README Mục 3.4, 3.5, BR04, BR05 và cấu trúc `rounds_metrics` thực tế trong `app.py`:
    {round_idx: {"precision": float, "recall": float, "map": float}}
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # Không mở cửa sổ GUI khi chạy test

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import EvaluationDataError, InvalidFeedbackError  # noqa: E402
from core.feedback.rocchio import rocchio_update  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    average_precision,
    evaluate_feedback_rounds,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)

DIM = 2302


def _basis(i: int, dim: int = DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def _random_unit(seed: int, dim: int = DIM) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


class _CBIRAssertions(unittest.TestCase):
    def assertRaisesCode(self, exc_cls, code, func, *args, **kwargs):
        with self.assertRaises(exc_cls) as ctx:
            func(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def assertUnitVector(self, vec, dim=DIM):
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (dim,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vec)), "Vector chứa NaN/Inf")
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)


# --------------------------------------------------------------------------- #
# rocchio_update (BR04, BR05)
# --------------------------------------------------------------------------- #
class TestRocchioUpdate(_CBIRAssertions):
    def setUp(self):
        self.q = _random_unit(10)
        self.rel = [_random_unit(11), _random_unit(12)]
        self.irrel = [_random_unit(13)]

    def test_output_shape_dtype_l2_finite(self):
        self.assertUnitVector(rocchio_update(self.q, self.rel, self.irrel))

    def test_moves_toward_relevant_and_away_from_irrelevant(self):
        # 3 vector trực giao: cosine ban đầu của q với relevant/irrelevant đều bằng 0.
        q, rel, irrel = _basis(0), _basis(1), _basis(2)
        q_new = rocchio_update(q, [rel], [irrel], alpha=1.0, beta=0.75, gamma=0.15)
        self.assertUnitVector(q_new)
        cos_rel_before, cos_irrel_before = float(q @ rel), float(q @ irrel)
        cos_rel_after, cos_irrel_after = float(q_new @ rel), float(q_new @ irrel)
        self.assertGreater(cos_rel_after, cos_rel_before, "q_new phải tiến gần nhóm Relevant")
        self.assertLess(cos_irrel_after, cos_irrel_before, "q_new phải bị đẩy xa nhóm Irrelevant")

    def test_only_relevant_vectors(self):
        self.assertUnitVector(rocchio_update(self.q, self.rel, []))

    def test_only_irrelevant_vectors(self):
        self.assertUnitVector(rocchio_update(self.q, [], self.irrel))

    def test_empty_feedback_raises(self):
        self.assertRaisesCode(InvalidFeedbackError, "ERR_FEEDBACK_INVALID", rocchio_update, self.q, [], [])

    def test_dimension_mismatch_raises(self):
        cases = {
            "relevant_100d": ([_random_unit(20, dim=100)], []),
            "irrelevant_100d": ([], [_random_unit(21, dim=100)]),
        }
        for name, (rel, irrel) in cases.items():
            with self.subTest(case=name):
                self.assertRaisesCode(
                    InvalidFeedbackError, "ERR_FEEDBACK_INVALID", rocchio_update, self.q, rel, irrel
                )


# --------------------------------------------------------------------------- #
# precision_at_k / recall_at_k / average_precision / mean_average_precision
# --------------------------------------------------------------------------- #
class TestRetrievalMetrics(_CBIRAssertions):
    LABELS = ["cat", "dog", "cat", "bird"]

    def test_precision_at_k_values(self):
        cases = [
            (self.LABELS, "cat", 4, 0.5),
            (self.LABELS, "cat", 1, 1.0),
            (self.LABELS, "cat", 2, 0.5),
            (self.LABELS, "bird", 3, 0.0),
        ]
        for labels, q, k, expected in cases:
            with self.subTest(query=q, k=k):
                self.assertAlmostEqual(precision_at_k(labels, q, k), expected, places=6)

    def test_recall_at_k_values(self):
        cases = [
            (self.LABELS, "cat", 4, 4, 0.5),
            (self.LABELS, "cat", 4, 1, 0.25),
            (self.LABELS, "cat", 3, 3, 2 / 3),
            (self.LABELS, "bird", 1, 3, 0.0),
        ]
        for labels, q, total_rel, k, expected in cases:
            with self.subTest(query=q, total_relevant=total_rel, k=k):
                self.assertAlmostEqual(recall_at_k(labels, q, total_rel, k), expected, places=6)

    def test_average_precision_values(self):
        cases = [
            (self.LABELS, "cat", 5 / 6),  # (1/1 + 2/3) / 2
            (["dog", "dog"], "dog", 1.0),
            (["dog", "cat", "cat"], "cat", (1 / 2 + 2 / 3) / 2),
            (self.LABELS, "fish", 0.0),  # không có ảnh đúng
        ]
        for labels, q, expected in cases:
            with self.subTest(labels=labels, query=q):
                self.assertAlmostEqual(average_precision(labels, q), expected, places=6)

    def test_mean_average_precision_value(self):
        all_retrieved = [self.LABELS, ["dog", "dog"]]
        self.assertAlmostEqual(
            mean_average_precision(all_retrieved, ["cat", "dog"]), (5 / 6 + 1.0) / 2, places=6
        )

    def test_metric_values_in_unit_interval(self):
        values = [
            precision_at_k(self.LABELS, "cat", 4),
            recall_at_k(self.LABELS, "cat", 4, 4),
            average_precision(self.LABELS, "cat"),
            mean_average_precision([self.LABELS], ["cat"]),
        ]
        for v in values:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    # ---- ERR_EVALUATION_DATA ---------------------------------------------
    def test_non_positive_k_raises(self):
        for k in (0, -1):
            with self.subTest(func="precision_at_k", k=k):
                self.assertRaisesCode(
                    EvaluationDataError, "ERR_EVALUATION_DATA", precision_at_k, self.LABELS, "cat", k
                )
            with self.subTest(func="recall_at_k", k=k):
                self.assertRaisesCode(
                    EvaluationDataError, "ERR_EVALUATION_DATA", recall_at_k, self.LABELS, "cat", 4, k
                )

    def test_non_positive_total_relevant_raises(self):
        for total in (0, -3):
            with self.subTest(total_relevant=total):
                self.assertRaisesCode(
                    EvaluationDataError, "ERR_EVALUATION_DATA", recall_at_k, self.LABELS, "cat", total, 4
                )

    def test_empty_query_label_raises(self):
        checks = {
            "precision_at_k": (precision_at_k, (self.LABELS, "", 4)),
            "recall_at_k": (recall_at_k, (self.LABELS, "", 4, 4)),
            "average_precision": (average_precision, (self.LABELS, "")),
        }
        for name, (func, args) in checks.items():
            with self.subTest(func=name):
                self.assertRaisesCode(EvaluationDataError, "ERR_EVALUATION_DATA", func, *args)

    def test_empty_retrieved_labels_raises(self):
        checks = {
            "precision_at_k": (precision_at_k, ([], "cat", 3)),
            "recall_at_k": (recall_at_k, ([], "cat", 4, 3)),
            "average_precision": (average_precision, ([], "cat")),
        }
        for name, (func, args) in checks.items():
            with self.subTest(func=name):
                self.assertRaisesCode(EvaluationDataError, "ERR_EVALUATION_DATA", func, *args)

    def test_map_empty_or_length_mismatch_raises(self):
        cases = {
            "empty": ([], []),
            "length_mismatch": ([self.LABELS, ["dog"]], ["cat"]),
        }
        for name, (all_ret, q_labels) in cases.items():
            with self.subTest(case=name):
                self.assertRaisesCode(
                    EvaluationDataError, "ERR_EVALUATION_DATA", mean_average_precision, all_ret, q_labels
                )


# --------------------------------------------------------------------------- #
# evaluate_feedback_rounds
# --------------------------------------------------------------------------- #
class TestEvaluateFeedbackRounds(_CBIRAssertions):
    # Khớp đúng key mà app.py dựng ở `_render_evaluation_tab` / `mock_rounds_metrics`.
    ROUNDS_METRICS = {
        0: {"precision": 0.58, "recall": 0.42, "map": 0.60},
        1: {"precision": 0.72, "recall": 0.56, "map": 0.74},
        2: {"precision": 0.83, "recall": 0.68, "map": 0.85},
    }

    def test_returns_matplotlib_figure(self):
        fig = evaluate_feedback_rounds(self.ROUNDS_METRICS)
        try:
            self.assertIsInstance(fig, Figure)
            self.assertGreaterEqual(len(fig.axes), 1)
        finally:
            plt.close(fig)

    def test_single_round_returns_figure(self):
        fig = evaluate_feedback_rounds({0: self.ROUNDS_METRICS[0]})
        try:
            self.assertIsInstance(fig, Figure)
        finally:
            plt.close(fig)

    def test_empty_dict_raises(self):
        self.assertRaisesCode(EvaluationDataError, "ERR_EVALUATION_DATA", evaluate_feedback_rounds, {})


if __name__ == "__main__":
    unittest.main()
