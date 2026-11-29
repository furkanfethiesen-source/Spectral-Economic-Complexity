"""Unit tests for spectral_solver module."""

import unittest

import numpy as np

from src.matrix_builder import BipartiteNetwork
from src.spectral_solver import (
    SpectralResults,
    build_normalized_bipartite_operator,
    build_product_similarity_matrix,
    build_similarity_matrix,
    compute_eci,
    compute_pci,
    solve_spectral_complexity,
)


class TestSpectralSolver(unittest.TestCase):
    """Test suite for Phase 3 spectral decomposition solver."""

    def setUp(self) -> None:
        # Construct a non-trivial bipartite network
        # 4 countries, 3 products
        # C0 exports P0, P1
        # C1 exports P0, P1, P2 (diversified)
        # C2 exports P1, P2
        # C3 exports P2 (specialized)
        self.M = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        self.diversity = self.M.sum(axis=1)  # [2., 3., 2., 1.]
        self.ubiquity = self.M.sum(axis=0)   # [2., 3., 3.]
        self.countries = ["C0", "C1", "C2", "C3"]
        self.products = ["P0", "P1", "P2"]

        self.network = BipartiteNetwork(
            M=self.M,
            rca=self.M,
            X=self.M * 100.0,
            countries=self.countries,
            products=self.products,
            year=2020,
        )

    def test_build_normalized_bipartite_operator(self) -> None:
        A = build_normalized_bipartite_operator(self.M, self.diversity, self.ubiquity)
        self.assertEqual(A.shape, (4, 3))
        # Element A[0, 0] = M[0, 0] / sqrt(k_c[0] * k_p[0]) = 1.0 / sqrt(2 * 2) = 0.5
        self.assertAlmostEqual(A[0, 0], 0.5)
        # Element A[0, 2] = 0.0
        self.assertEqual(A[0, 2], 0.0)

    def test_build_normalized_bipartite_operator_zero_degree_guard(self) -> None:
        zero_div = np.array([1.0, 0.0, 2.0])
        zero_ubiq = np.array([1.0, 2.0])
        dummy_M = np.ones((3, 2))
        with self.assertRaises(ValueError):
            build_normalized_bipartite_operator(dummy_M, zero_div, zero_ubiq)

    def test_similarity_matrix_properties(self) -> None:
        S = build_similarity_matrix(self.M, self.diversity, self.ubiquity)
        # 1. Must be symmetric
        np.testing.assert_allclose(S, S.T, atol=1e-12)
        # 2. Must be positive semi-definite (eigenvalues >= 0)
        evals = np.linalg.eigvalsh(S)
        self.assertTrue(np.all(evals >= -1e-10))
        # 3. Largest eigenvalue should be 1.0
        self.assertAlmostEqual(evals[-1], 1.0, places=6)

    def test_product_similarity_matrix_properties(self) -> None:
        S_p = build_product_similarity_matrix(self.M, self.diversity, self.ubiquity)
        # 1. Must be symmetric
        np.testing.assert_allclose(S_p, S_p.T, atol=1e-12)
        # 2. Must be positive semi-definite
        evals_p = np.linalg.eigvalsh(S_p)
        self.assertTrue(np.all(evals_p >= -1e-10))
        # 3. Largest eigenvalue should be 1.0
        self.assertAlmostEqual(evals_p[-1], 1.0, places=6)

    def test_eigenvalue_duality(self) -> None:
        # Non-zero eigenvalues of S (C x C) and S_p (P x P) must match (Singular Value Duality)
        S_c = build_similarity_matrix(self.M, self.diversity, self.ubiquity)
        S_p = build_product_similarity_matrix(self.M, self.diversity, self.ubiquity)
        evals_c = np.linalg.eigvalsh(S_c)
        evals_p = np.linalg.eigvalsh(S_p)

        # Second largest eigenvalues must match
        lambda2_c = evals_c[-2]
        lambda2_p = evals_p[-2]
        self.assertAlmostEqual(lambda2_c, lambda2_p, places=6)

    def test_similarity_eigenvector_matches_markov_matrix(self) -> None:
        # Verify that v_2 = D_c^(-1/2) u_2 is an eigenvector of asymmetric M_tilde
        # M_tilde = D_c^(-1) M D_p^(-1) M^T
        D_c_inv = np.diag(1.0 / self.diversity)
        D_p_inv = np.diag(1.0 / self.ubiquity)
        M_tilde = D_c_inv @ self.M @ D_p_inv @ self.M.T

        S = build_similarity_matrix(self.M, self.diversity, self.ubiquity)
        evals, evecs = np.linalg.eigh(S)
        lambda2 = evals[-2]
        u2 = evecs[:, -2]
        v2 = u2 / np.sqrt(self.diversity)

        # M_tilde @ v_2 should equal lambda_2 * v_2
        lhs = M_tilde @ v2
        rhs = lambda2 * v2
        np.testing.assert_allclose(lhs, rhs, atol=1e-8)

    def test_compute_eci_properties(self) -> None:
        eci, lambda2 = compute_eci(self.M, self.diversity, self.ubiquity)
        self.assertEqual(len(eci), 4)
        self.assertGreater(lambda2, 0.0)
        self.assertLess(lambda2, 1.0)

        # Check Z-score standardization: mean=0, std=1
        self.assertAlmostEqual(float(np.mean(eci)), 0.0, places=7)
        self.assertAlmostEqual(float(np.std(eci)), 1.0, places=7)

        # Check sign alignment: correlation with diversity must be positive
        corr = np.corrcoef(eci, self.diversity)[0, 1]
        self.assertGreater(corr, 0.0)

    def test_compute_pci_properties(self) -> None:
        eci, _ = compute_eci(self.M, self.diversity, self.ubiquity)
        pci, lambda2_p = compute_pci(self.M, self.diversity, self.ubiquity, eci=eci)
        self.assertEqual(len(pci), 3)

        # Check Z-score standardization: mean=0, std=1
        self.assertAlmostEqual(float(np.mean(pci)), 0.0, places=7)
        self.assertAlmostEqual(float(np.std(pci)), 1.0, places=7)

        # Check sign alignment: correlation with exporter ECI must be positive
        avg_exporter_eci = np.dot(self.M.T, eci) / self.ubiquity
        corr = np.corrcoef(pci, avg_exporter_eci)[0, 1]
        self.assertGreater(corr, 0.0)

    def test_compute_pci_without_eci(self) -> None:
        """Test compute_pci when eci is None; should fallback to average diversity alignment."""
        pci, lambda2_p = compute_pci(self.M, self.diversity, self.ubiquity, eci=None)
        self.assertEqual(len(pci), 3)
        self.assertAlmostEqual(float(np.mean(pci)), 0.0, places=7)
        self.assertAlmostEqual(float(np.std(pci)), 1.0, places=7)

        # Sign should align positively with average diversity of exporting countries
        target_ref = np.dot(self.M.T, self.diversity) / self.ubiquity
        corr = np.corrcoef(pci, target_ref)[0, 1]
        self.assertGreater(corr, 0.0)

    def test_solve_spectral_complexity(self) -> None:
        res = solve_spectral_complexity(self.network)
        self.assertIsInstance(res, SpectralResults)
        self.assertEqual(res.year, 2020)
        self.assertEqual(len(res.eci), 4)
        self.assertEqual(len(res.pci), 3)
        self.assertFalse(hasattr(res, "lambda2_product"))
        self.assertAlmostEqual(res.lambda2, res.lambda2_country, places=12)
        self.assertGreater(res.lambda2, 0.0)
        self.assertLess(res.lambda2, 1.0)

        # Check pandas Series properties
        self.assertEqual(list(res.eci_series.index), self.countries)
        self.assertEqual(list(res.pci_series.index), self.products)
        self.assertEqual(res.eci_series.name, "ECI")
        self.assertEqual(res.pci_series.name, "PCI")

    def test_dimension_validation(self) -> None:
        single_c_M = np.array([[1.0, 1.0]])
        with self.assertRaises(ValueError):
            compute_eci(single_c_M, np.array([2.0]), np.array([1.0, 1.0]))

        single_p_M = np.array([[1.0], [1.0]])
        with self.assertRaises(ValueError):
            compute_pci(single_p_M, np.array([1.0, 1.0]), np.array([2.0]))


if __name__ == "__main__":
    unittest.main()
