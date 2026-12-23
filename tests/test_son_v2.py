"""Kiểm thử nâng cấp v2.0 phần của Bùi Ngọc Tùng Sơn (2351160546).

Bao gồm:
- Đợt 2: `pseudo_relevance_feedback` trong `core/feedback/rocchio.py`
- Đợt 3: `alpha_query_expansion`, `LinearSVMFeedback`, `svm_active_feedback_update`
         trong `core/feedback/svm_rf.py`
- Đợt 3: PR-Curve, Confusion Matrix Top-K, PCA 2D, t-SNE 2D, scatter plot
         trong `evaluation/visualize.py`
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import EvaluationDataError, InvalidFeedbackError  # noqa: E402
from core.feedback.rocchio import pseudo_relevance_feedback  # noqa: E402
from core.feedback.svm_rf import (  # noqa: E402
    LinearSVMFeedback,
    alpha_query_expansion,
    svm_active_feedback_update,
)
from evaluation.visualize import (  # noqa: E402
    compute_confusion_matrix_topk,
    compute_pca_2d,
    compute_precision_recall_curve,
    compute_tsne_2d,
    plot_confusion_matrix_topk,
    plot_embedding_2d,
    plot_precision_recall_curve,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0.0 else v


def _basis(idx: int, dim: int = 32) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


class TestPseudoRelevanceFeedback(unittest.TestCase):
    def test_moves_toward_top_k_candidates(self):
        q = _basis(0)
        cands = [_basis(1), _basis(2), _basis(3)]
        q_prf = pseudo_relevance_feedback(q, cands, top_k=1, alpha=1.0, beta=0.75)
        self.assertEqual(q_prf.shape, (32,))
        self.assertEqual(q_prf.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(q_prf), 1.0, atol=1e-5)
        self.assertGreater(float(q_prf @ cands[0]), float(q_prf @ cands[1]))

    def test_respects_scores_ordering(self):
        q = _basis(0)
        cands = [_basis(1), _basis(2)]
        q_prf = pseudo_relevance_feedback(q, cands, top_k=1, scores=[0.2, 0.9])
        self.assertGreater(float(q_prf @ cands[1]), float(q_prf @ cands[0]))

    def test_top_k_larger_than_candidates(self):
        q = _basis(0)
        cands = [_basis(1), _basis(2)]
        q_prf = pseudo_relevance_feedback(q, cands, top_k=10)
        np.testing.assert_allclose(np.linalg.norm(q_prf), 1.0, atol=1e-5)

    def test_invalid_inputs_raise(self):
        q = _basis(0)
        with self.assertRaises(InvalidFeedbackError) as ctx:
            pseudo_relevance_feedback(q, [], top_k=3)
        self.assertEqual(ctx.exception.code, "ERR_FEEDBACK_INVALID")

        with self.assertRaises(InvalidFeedbackError):
            pseudo_relevance_feedback(q, [_basis(1)], top_k=0)

        with self.assertRaises(InvalidFeedbackError):
            pseudo_relevance_feedback(q, [_basis(1)], top_k=1, scores=[0.5, 0.6])


class TestAlphaQEAndLinearSVM(unittest.TestCase):
    def test_alpha_qe_unit_and_prefers_closer_vector(self):
        q = _basis(0, dim=16)
        near = _unit(_basis(0, dim=16) * 0.9 + _basis(1, dim=16) * 0.4)
        far = _unit(_basis(0, dim=16) * 0.2 + _basis(2, dim=16) * 0.98)
        q_new = alpha_query_expansion(q, [near, far], alpha=3.0)
        self.assertEqual(q_new.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(q_new), 1.0, atol=1e-5)
        self.assertGreater(float(q_new @ near), float(q_new @ far))

    def test_alpha_qe_empty_raises(self):
        with self.assertRaises(InvalidFeedbackError) as ctx:
            alpha_query_expansion(_basis(0, dim=16), [])
        self.assertEqual(ctx.exception.code, "ERR_FEEDBACK_INVALID")

    def test_svm_separates_relevant_from_irrelevant(self):
        rng = np.random.default_rng(7)
        rel = [_unit(np.array([1.0, 0.1, 0.0, 0.0]) + 0.05 * rng.normal(size=4)) for _ in range(5)]
        irrel = [_unit(np.array([-1.0, 0.1, 0.0, 0.0]) + 0.05 * rng.normal(size=4)) for _ in range(5)]
        svm = LinearSVMFeedback(c_reg=2.0, learning_rate=0.1, epochs=150, random_state=42)
        svm.fit(rel, irrel)
        rel_scores = svm.decision_function(np.stack(rel))
        irrel_scores = svm.decision_function(np.stack(irrel))
        self.assertTrue(np.all(rel_scores > irrel_scores))
        np.testing.assert_allclose(np.linalg.norm(svm.get_query_vector()), 1.0, atol=1e-5)

    def test_svm_active_sampling_picks_boundary_points(self):
        rel = [np.array([1.0, 0.0], dtype=np.float32)]
        irrel = [np.array([-1.0, 0.0], dtype=np.float32)]
        svm = LinearSVMFeedback(c_reg=1.0, learning_rate=0.1, epochs=100)
        svm.fit(rel, irrel)
        # Candidate 2 is right on the decision boundary (x ~ 0)
        cands = np.array([[0.9, 0.1], [-0.9, 0.1], [0.0, 1.0], [0.05, 0.5]], dtype=np.float32)
        picked = svm.select_active_samples(cands, n_samples=2, exclude_indices=[])
        self.assertEqual(len(picked), 2)
        self.assertIn(2, picked)
        picked_excl = svm.select_active_samples(cands, n_samples=2, exclude_indices=[2])
        self.assertNotIn(2, picked_excl)

    def test_svm_single_class_and_wrapper(self):
        q = _basis(0, dim=8)
        out_rel = svm_active_feedback_update(q, [_basis(1, dim=8)], [], candidate_vectors=np.stack([_basis(1, 8), _basis(2, 8)]))
        np.testing.assert_allclose(np.linalg.norm(out_rel["query_vector"]), 1.0, atol=1e-5)
        self.assertEqual(len(out_rel["ranking"]), 2)
        self.assertEqual(len(out_rel["active_query_indices"]), 2)

        with self.assertRaises(InvalidFeedbackError):
            svm_active_feedback_update(q, [], [])


class TestVisualization(unittest.TestCase):
    def test_pr_curve_values_and_plot(self):
        retrieved = [["cat", "dog", "cat", "bird"], ["dog", "dog", "cat", "bird"]]
        q_labels = ["cat", "dog"]
        r_grid, mean_p, map_val = compute_precision_recall_curve(retrieved, q_labels, num_points=11)
        self.assertEqual(r_grid.shape, (11,))
        self.assertEqual(mean_p.shape, (11,))
        self.assertTrue(np.all((mean_p >= 0.0) & (mean_p <= 1.0)))
        self.assertAlmostEqual(map_val, (5 / 6 + 1.0) / 2, places=6)

        fig = plot_precision_recall_curve({"Test": (r_grid, mean_p, map_val)})
        try:
            self.assertIsInstance(fig, Figure)
        finally:
            plt.close(fig)

    def test_confusion_matrix_topk_and_plot(self):
        retrieved = [["cat", "cat", "dog"], ["dog", "dog", "cat"]]
        q_labels = ["cat", "dog"]
        cm, classes = compute_confusion_matrix_topk(retrieved, q_labels, top_k=2)
        self.assertEqual(classes, ["cat", "dog"])
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(float(cm.sum()), 4.0)
        fig = plot_confusion_matrix_topk(cm, classes, normalize=True)
        try:
            self.assertIsInstance(fig, Figure)
        finally:
            plt.close(fig)

    def test_pca_and_tsne_2d_and_scatter(self):
        rng = np.random.default_rng(123)
        c1 = rng.normal(loc=2.0, scale=0.2, size=(10, 8))
        c2 = rng.normal(loc=-2.0, scale=0.2, size=(10, 8))
        vecs = np.vstack([c1, c2]).astype(np.float32)
        labels = ["a"] * 10 + ["b"] * 10

        pca = compute_pca_2d(vecs)
        self.assertEqual(pca.shape, (20, 2))

        tsne_1 = compute_tsne_2d(vecs, perplexity=5.0, n_iter=120, random_state=42)
        tsne_2 = compute_tsne_2d(vecs, perplexity=5.0, n_iter=120, random_state=42)
        self.assertEqual(tsne_1.shape, (20, 2))
        self.assertTrue(np.all(np.isfinite(tsne_1)))
        np.testing.assert_allclose(tsne_1, tsne_2, atol=1e-6)

        fig = plot_embedding_2d(tsne_1, labels)
        try:
            self.assertIsInstance(fig, Figure)
        finally:
            plt.close(fig)

    def test_visualization_invalid_inputs(self):
        with self.assertRaises(EvaluationDataError):
            compute_precision_recall_curve([], [])
        with self.assertRaises(EvaluationDataError):
            compute_confusion_matrix_topk([["a"]], ["a"], top_k=0)
        with self.assertRaises(EvaluationDataError):
            compute_tsne_2d(np.zeros((2, 4)))


if __name__ == "__main__":
    unittest.main()
