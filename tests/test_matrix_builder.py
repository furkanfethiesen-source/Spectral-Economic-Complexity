"""Unit tests for matrix_builder module."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.matrix_builder import (
    AnalysisParams,
    BipartiteNetwork,
    build_bipartite_network,
    compute_rca,
    pivot_trade_data,
    prune_isolated_nodes,
    threshold_rca,
)


class TestMatrixBuilder(unittest.TestCase):
    """Test suite for bipartite matrix builder functions."""

    def setUp(self) -> None:
        self.sample_df = pd.DataFrame([
            {"country_iso3_code": "C1", "product_hs92_code": "P1", "year": 2000, "export_value": 100.0},
            {"country_iso3_code": "C1", "product_hs92_code": "P2", "year": 2000, "export_value": 200.0},
            {"country_iso3_code": "C2", "product_hs92_code": "P1", "year": 2000, "export_value": 300.0},
            {"country_iso3_code": "C2", "product_hs92_code": "P2", "year": 2000, "export_value": 0.0},
            {"country_iso3_code": "C3", "product_hs92_code": "P3", "year": 2000, "export_value": 50.0},
            {"country_iso3_code": "C1", "product_hs92_code": "P1", "year": 2001, "export_value": 150.0},
        ])

    def test_pivot_trade_data(self) -> None:
        X, countries, products = pivot_trade_data(self.sample_df, target_year=2000)
        self.assertEqual(X.shape, (3, 3))
        self.assertEqual(countries, ["C1", "C2", "C3"])
        self.assertEqual(products, ["P1", "P2", "P3"])
        self.assertEqual(X.dtype, np.float64)

        np.testing.assert_array_equal(X[0], [100.0, 200.0, 0.0])
        np.testing.assert_array_equal(X[1], [300.0, 0.0, 0.0])
        np.testing.assert_array_equal(X[2], [0.0, 0.0, 50.0])

    def test_pivot_trade_data_invalid_year(self) -> None:
        with self.assertRaises(ValueError):
            pivot_trade_data(self.sample_df, target_year=1990)

    def test_compute_rca_vectorized(self) -> None:
        X = np.array([[10.0, 20.0], [30.0, 0.0]], dtype=np.float64)
        rca = compute_rca(X)
        expected = np.array([[0.5, 2.0], [1.5, 0.0]])
        np.testing.assert_allclose(rca, expected, rtol=1e-5)

    def test_compute_rca_zero_division_guard(self) -> None:
        X = np.array([[0.0, 0.0], [0.0, 10.0]], dtype=np.float64)
        rca = compute_rca(X)
        self.assertFalse(np.isnan(rca).any())
        self.assertFalse(np.isinf(rca).any())
        self.assertEqual(rca[0, 0], 0.0)
        self.assertEqual(rca[0, 1], 0.0)

    def test_threshold_rca(self) -> None:
        rca = np.array([[0.5, 2.0], [1.0, 0.2]])
        M = threshold_rca(rca, threshold=1.0)
        expected = np.array([[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(M, expected)
        self.assertEqual(M.dtype, np.float64)

    def test_prune_isolated_nodes_iterative(self) -> None:
        M = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        countries = ["C0", "C1", "C2"]
        products = ["P0", "P1", "P2"]

        pruned_M, pruned_c, pruned_p, _, _ = prune_isolated_nodes(M, countries, products)

        self.assertEqual(pruned_M.shape, (2, 2))
        self.assertEqual(pruned_c, ["C0", "C2"])
        self.assertEqual(pruned_p, ["P0", "P1"])
        self.assertTrue(np.all(pruned_M.sum(axis=1) > 0))
        self.assertTrue(np.all(pruned_M.sum(axis=0) > 0))

    def test_prune_isolated_cascade(self) -> None:
        M = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
        ])
        countries = ["C0", "C1"]
        products = ["P0", "P1"]
        pruned_M, pruned_c, pruned_p, _, _ = prune_isolated_nodes(M, countries, products)

        self.assertEqual(pruned_M.shape, (1, 1))
        self.assertEqual(pruned_c, ["C1"])
        self.assertEqual(pruned_p, ["P0"])
        self.assertEqual(pruned_M[0, 0], 1.0)

    def test_threshold_rca_exact_boundary(self) -> None:
        """Test threshold_rca boundary behavior: RCA >= 1.0 is 1.0, strictly < 1.0 is 0.0."""
        rca = np.array([
            [1.0, 0.99999],
            [1.00001, 0.0],
        ], dtype=np.float64)
        M = threshold_rca(rca, threshold=1.0)
        expected = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
        ], dtype=np.float64)
        np.testing.assert_array_equal(M, expected)
        # Verify exact 1.0 inclusion
        self.assertEqual(M[0, 0], 1.0)
        self.assertEqual(M[0, 1], 0.0)

    def test_build_bipartite_network(self) -> None:
        net = build_bipartite_network(self.sample_df, target_year=2000, threshold=1.0, prune=True)
        self.assertIsInstance(net, BipartiteNetwork)
        self.assertEqual(net.year, 2000)
        self.assertEqual(net.M.shape, (3, 3))
        self.assertTrue(np.all(net.M.sum(axis=1) > 0))
        self.assertTrue(np.all(net.M.sum(axis=0) > 0))

        # Test diversity and ubiquity properties
        np.testing.assert_array_equal(net.diversity, net.M.sum(axis=1))
        np.testing.assert_array_equal(net.ubiquity, net.M.sum(axis=0))
        self.assertEqual(len(net.diversity), len(net.countries))
        self.assertEqual(len(net.ubiquity), len(net.products))

    def test_build_bipartite_network_with_pruning(self) -> None:
        """Test build_bipartite_network where pruning is triggered and drops zero-degree entities."""
        # C3 only exports P1 with a tiny fraction so RCA < 1
        # C1 exports P1 (1000) and P2 (100)
        # C2 exports P2 (1000)
        # C3 exports P1 (1.0) and P2 (1.0) -> global P1=1001, P2=1101, C3 share will be very low
        # Even simpler: C4 has 0 exports across all products, P3 has 0 exports across all countries
        df_prune = pd.DataFrame([
            {"country_iso3_code": "C1", "product_hs92_code": "P1", "year": 2000, "export_value": 1000.0},
            {"country_iso3_code": "C1", "product_hs92_code": "P2", "year": 2000, "export_value": 0.0},
            {"country_iso3_code": "C2", "product_hs92_code": "P1", "year": 2000, "export_value": 0.0},
            {"country_iso3_code": "C2", "product_hs92_code": "P2", "year": 2000, "export_value": 1000.0},
            # C3 exports very small amount of P1 and P2, but world trade is dominated by C1 and C2
            # Let's add C_isolated with 0 exports
            {"country_iso3_code": "C_ISO", "product_hs92_code": "P1", "year": 2000, "export_value": 0.0},
            {"country_iso3_code": "C_ISO", "product_hs92_code": "P2", "year": 2000, "export_value": 0.0},
            # P_isolated is not exported by any country
            {"country_iso3_code": "C1", "product_hs92_code": "P_ISO", "year": 2000, "export_value": 0.0},
            {"country_iso3_code": "C2", "product_hs92_code": "P_ISO", "year": 2000, "export_value": 0.0},
        ])
        net = build_bipartite_network(df_prune, target_year=2000, threshold=1.0, prune=True)
        # C_ISO and P_ISO must be pruned
        self.assertNotIn("C_ISO", net.countries)
        self.assertNotIn("P_ISO", net.products)
        self.assertEqual(net.M.shape, (2, 2))
        self.assertEqual(net.countries, ["C1", "C2"])
        self.assertEqual(net.products, ["P1", "P2"])
        self.assertTrue(np.all(net.diversity > 0))
        self.assertTrue(np.all(net.ubiquity > 0))

    def test_analysis_params_defaults(self) -> None:
        params = AnalysisParams()
        self.assertEqual(params.rca_threshold, 1.0)
        self.assertEqual(params.start_year, 1995)
        self.assertEqual(params.end_year, 2024)
        self.assertTrue(params.raw_data_path.is_absolute())
        self.assertEqual(params.raw_data_path.name, "hs92_country_product_year_1.csv")
        self.assertEqual(params.raw_data_4digit_path.name, "hs92_country_product_year_4.csv")
        self.assertEqual(params.official_rankings_path.name, "growth_proj_eci_rankings.csv")


if __name__ == "__main__":
    unittest.main()
