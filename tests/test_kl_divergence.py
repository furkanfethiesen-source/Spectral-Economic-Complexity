"""Unit tests for kl_divergence module."""

import unittest

import numpy as np

from src.kl_divergence import (
    compute_pairwise_portfolio_divergence,
    compute_specialization_divergence,
    compute_spectral_density_divergence,
    compute_temporal_structural_velocity,
    jeffreys_divergence,
    jensen_shannon_distance,
    jensen_shannon_divergence,
    kullback_leibler_divergence,
    normalize_probability_distribution,
)


class TestKLDivergence(unittest.TestCase):
    """Test suite for Kullback-Leibler and information-theoretic divergence metrics."""

    def setUp(self) -> None:
        # Define sample probability distributions
        self.P = np.array([0.5, 0.25, 0.25], dtype=np.float64)
        self.Q = np.array([0.33, 0.33, 0.34], dtype=np.float64)
        self.R = np.array([0.1, 0.1, 0.8], dtype=np.float64)

        # 3 countries, 4 products export matrix
        self.X = np.array([
            [100.0, 50.0, 10.0, 0.0],
            [10.0, 80.0, 90.0, 100.0],
            [0.0, 0.0, 5.0, 200.0],
        ], dtype=np.float64)

    def test_normalize_probability_distribution(self) -> None:
        arr = np.array([[10.0, 0.0], [5.0, 5.0]])
        P_norm = normalize_probability_distribution(arr, axis=1, epsilon=1e-6)
        self.assertEqual(P_norm.shape, (2, 2))
        np.testing.assert_allclose(P_norm.sum(axis=1), np.array([1.0, 1.0]), atol=1e-10)
        self.assertTrue(np.all(P_norm > 0))

    def test_kl_divergence_properties(self) -> None:
        # Identity of indiscernibles: D_KL(P || P) == 0
        kl_self = kullback_leibler_divergence(self.P, self.P, base=2.0)
        self.assertAlmostEqual(float(kl_self), 0.0, places=6)

        # Non-negativity: D_KL(P || Q) >= 0
        kl_pq = kullback_leibler_divergence(self.P, self.Q, base=2.0)
        self.assertGreater(float(kl_pq), 0.0)

        # Asymmetry: D_KL(P || Q) != D_KL(Q || P)
        kl_qp = kullback_leibler_divergence(self.Q, self.P, base=2.0)
        self.assertNotAlmostEqual(float(kl_pq), float(kl_qp), places=3)

    def test_jsd_properties(self) -> None:
        # Identity
        jsd_self = jensen_shannon_divergence(self.P, self.P, base=2.0)
        self.assertAlmostEqual(float(jsd_self), 0.0, places=6)

        # Symmetry: JSD(P || Q) == JSD(Q || P)
        jsd_pq = jensen_shannon_divergence(self.P, self.Q, base=2.0)
        jsd_qp = jensen_shannon_divergence(self.Q, self.P, base=2.0)
        self.assertAlmostEqual(float(jsd_pq), float(jsd_qp), places=8)

        # Boundedness: 0 <= JSD <= 1 (base 2)
        self.assertGreaterEqual(float(jsd_pq), 0.0)
        self.assertLessEqual(float(jsd_pq), 1.0)

    def test_js_distance_triangle_inequality(self) -> None:
        # Triangle inequality: d(P, R) <= d(P, Q) + d(Q, R)
        d_pr = float(jensen_shannon_distance(self.P, self.R, base=2.0))
        d_pq = float(jensen_shannon_distance(self.P, self.Q, base=2.0))
        d_qr = float(jensen_shannon_distance(self.Q, self.R, base=2.0))

        self.assertLessEqual(d_pr, d_pq + d_qr + 1e-12)

    def test_jeffreys_divergence(self) -> None:
        # D_sym(P, Q) == D_KL(P || Q) + D_KL(Q || P)
        jeff = jeffreys_divergence(self.P, self.Q, base=2.0)
        kl_pq = kullback_leibler_divergence(self.P, self.Q, base=2.0)
        kl_qp = kullback_leibler_divergence(self.Q, self.P, base=2.0)
        self.assertAlmostEqual(float(jeff), float(kl_pq + kl_qp), places=8)

    def test_compute_specialization_divergence(self) -> None:
        spec_div = compute_specialization_divergence(self.X, base=2.0)
        self.assertEqual(len(spec_div), 3)
        self.assertTrue(np.all(spec_div >= 0.0))

        # Country 2 is heavily concentrated in product 3, should have high specialization divergence
        self.assertGreater(spec_div[2], spec_div[1])

    def test_compute_temporal_structural_velocity(self) -> None:
        # If trade matrix does not change, velocity is 0
        v_zero = compute_temporal_structural_velocity(self.X, self.X, metric="jsd")
        np.testing.assert_allclose(v_zero, np.zeros(3), atol=1e-6)

        # Shift in trade creates positive velocity
        X_shifted = self.X.copy()
        X_shifted[0, :] = [0.0, 10.0, 50.0, 100.0]  # Country 0 transformed
        v_pos = compute_temporal_structural_velocity(self.X, X_shifted, metric="jsd")
        self.assertGreater(v_pos[0], 0.0)
        self.assertAlmostEqual(v_pos[1], 0.0, places=6)

    def test_compute_pairwise_portfolio_divergence(self) -> None:
        D = compute_pairwise_portfolio_divergence(self.X, metric="jsd_distance")
        self.assertEqual(D.shape, (3, 3))
        # Symmetry
        np.testing.assert_allclose(D, D.T, atol=1e-12)
        # Zero diagonal
        np.testing.assert_allclose(np.diag(D), np.zeros(3), atol=1e-12)
        # Off-diagonals strictly positive
        self.assertGreater(D[0, 1], 0.0)
        self.assertGreater(D[1, 2], 0.0)

    def test_compute_spectral_density_divergence(self) -> None:
        eig1 = np.array([0.0, 0.5, 1.2, 2.5])
        eig2 = np.array([0.0, 0.5, 1.2, 2.5])
        eig3 = np.array([0.0, 0.1, 0.2, 4.0])

        # Identical spectra -> 0 divergence
        div_ident = compute_spectral_density_divergence(eig1, eig2)
        self.assertAlmostEqual(div_ident, 0.0, places=6)

        # Non-identical spectra -> positive divergence
        div_diff = compute_spectral_density_divergence(eig1, eig3)
        self.assertGreater(div_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
