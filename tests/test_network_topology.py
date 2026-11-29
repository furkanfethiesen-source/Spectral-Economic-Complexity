"""Unit tests for network_topology module."""

import unittest

import numpy as np
import pandas as pd

from src.matrix_builder import BipartiteNetwork
from src.network_topology import (
    NetworkTopologyResults,
    analyze_network_topology,
    compute_density,
    compute_distance,
    compute_mst,
    compute_opportunity_gain,
    compute_product_space_backbone,
    compute_proximity,
    count_connected_components,
    extract_mst_edges,
)


class TestNetworkTopology(unittest.TestCase):
    """Test suite for product space topology and proximity network functions."""

    def setUp(self) -> None:
        # 3 countries, 4 products
        # C1: P1, P2
        # C2: P1, P3
        # C3: P2, P3, P4
        self.M = np.array([
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 1, 1],
        ], dtype=np.int64)
        self.countries = ["C1", "C2", "C3"]
        self.products = ["P1", "P2", "P3", "P4"]

        self.network = BipartiteNetwork(
            M=self.M,
            rca=self.M.astype(np.float64),
            X=self.M.astype(np.float64) * 100.0,
            countries=self.countries,
            products=self.products,
            year=2000,
        )

    def test_compute_proximity_symmetry_and_diagonal(self) -> None:
        phi = compute_proximity(self.M)
        self.assertEqual(phi.shape, (4, 4))
        # Exact symmetry
        np.testing.assert_array_equal(phi, phi.T)
        # Unit diagonal
        np.testing.assert_allclose(np.diag(phi), 1.0)
        # Values bounded in [0, 1]
        self.assertTrue(np.all(phi >= 0.0))
        self.assertTrue(np.all(phi <= 1.0))

    def test_compute_proximity_analytical_values(self) -> None:
        # Ubiquities: P1=2, P2=2, P3=2, P4=1
        # Co-exports:
        # (P1, P2): C1 exports both -> 1. denom = max(2, 2) = 2 -> 0.5
        # (P1, P3): C2 exports both -> 1. denom = max(2, 2) = 2 -> 0.5
        # (P1, P4): none exports both -> 0. denom = max(2, 1) = 2 -> 0.0
        # (P2, P3): C3 exports both -> 1. denom = max(2, 2) = 2 -> 0.5
        # (P2, P4): C3 exports both -> 1. denom = max(2, 1) = 2 -> 0.5
        # (P3, P4): C3 exports both -> 1. denom = max(2, 1) = 2 -> 0.5
        phi = compute_proximity(self.M)

        expected = np.array([
            [1.0, 0.5, 0.5, 0.0],
            [0.5, 1.0, 0.5, 0.5],
            [0.5, 0.5, 1.0, 0.5],
            [0.0, 0.5, 0.5, 1.0],
        ])
        np.testing.assert_allclose(phi, expected, rtol=1e-6)

    def test_compute_proximity_zero_ubiquity_handling(self) -> None:
        # Product with 0 ubiquity
        M_with_zero = np.array([
            [1, 0],
            [1, 0],
        ], dtype=np.int64)
        phi = compute_proximity(M_with_zero)
        self.assertFalse(np.isnan(phi).any())
        self.assertFalse(np.isinf(phi).any())
        self.assertEqual(phi[0, 1], 0.0)
        self.assertEqual(phi[1, 0], 0.0)
        self.assertEqual(phi[0, 0], 1.0)
        # Ubiquity of product 1 is zero; its self-proximity on diagonal must be 0.0
        self.assertEqual(phi[1, 1], 0.0)

    def test_compute_proximity_invalid_dimension(self) -> None:
        with self.assertRaises(ValueError):
            compute_proximity(np.array([1, 2, 3]))

    def test_compute_mst_properties(self) -> None:
        phi = np.array([
            [1.0, 0.7, 0.2, 0.1],
            [0.7, 1.0, 0.8, 0.3],
            [0.2, 0.8, 1.0, 0.9],
            [0.1, 0.3, 0.9, 1.0],
        ])
        mst = compute_mst(phi)

        self.assertEqual(mst.shape, (4, 4))
        # MST must be symmetric
        np.testing.assert_array_equal(mst, mst.T)
        # Diagonal must be 0
        np.testing.assert_array_equal(np.diag(mst), 0.0)

        # In a connected tree with 4 nodes, there must be exactly 3 undirected edges (6 directed entries)
        num_edges = np.count_nonzero(np.triu(mst, k=1))
        self.assertEqual(num_edges, 3)

        # Expected maximum spanning tree edges: (2, 3) with 0.9, (1, 2) with 0.8, (0, 1) with 0.7
        self.assertEqual(mst[2, 3], 0.9)
        self.assertEqual(mst[1, 2], 0.8)
        self.assertEqual(mst[0, 1], 0.7)
        self.assertEqual(mst[0, 3], 0.0)

    def test_compute_mst_trivial_cases(self) -> None:
        # P = 1
        mst_single = compute_mst(np.array([[1.0]]))
        self.assertEqual(mst_single.shape, (1, 1))
        self.assertEqual(mst_single[0, 0], 0.0)

        # Invalid shape
        with self.assertRaises(ValueError):
            compute_mst(np.array([[1.0, 0.5]]))

    def test_extract_mst_edges(self) -> None:
        mst = np.array([
            [0.0, 0.7, 0.0],
            [0.7, 0.0, 0.9],
            [0.0, 0.9, 0.0],
        ])
        df = extract_mst_edges(mst, ["P1", "P2", "P3"])

        self.assertEqual(len(df), 2)
        self.assertListEqual(list(df.columns), ["product_u", "product_v", "proximity"])
        # Sorted descending by proximity
        self.assertEqual(df.iloc[0]["proximity"], 0.9)
        self.assertEqual(df.iloc[0]["product_u"], "P2")
        self.assertEqual(df.iloc[0]["product_v"], "P3")
        self.assertEqual(df.iloc[1]["proximity"], 0.7)

    def test_extract_mst_edges_mismatched_length(self) -> None:
        mst = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            extract_mst_edges(mst, ["P1", "P2"])

    def test_compute_product_space_backbone(self) -> None:
        phi = np.array([
            [1.0, 0.7, 0.6, 0.1],
            [0.7, 1.0, 0.8, 0.3],
            [0.6, 0.8, 1.0, 0.9],
            [0.1, 0.3, 0.9, 1.0],
        ])
        # MST contains: (0, 1)=0.7, (1, 2)=0.8, (2, 3)=0.9
        # (0, 2) has proximity 0.6. With threshold=0.55, it should also be included in backbone.
        # (1, 3) has proximity 0.3 < 0.55 and not in MST, so excluded.
        backbone = compute_product_space_backbone(phi, threshold=0.55)

        self.assertEqual(backbone.shape, (4, 4))
        np.testing.assert_array_equal(backbone, backbone.T)
        self.assertEqual(backbone[0, 1], 0.7)
        self.assertEqual(backbone[1, 2], 0.8)
        self.assertEqual(backbone[2, 3], 0.9)
        self.assertEqual(backbone[0, 2], 0.6)
        self.assertEqual(backbone[1, 3], 0.0)

    def test_compute_density_and_distance(self) -> None:
        phi = compute_proximity(self.M)
        density = compute_density(self.M, phi)
        distance = compute_distance(self.M, phi, density=density)

        self.assertEqual(density.shape, (3, 4))
        self.assertEqual(distance.shape, (3, 4))

        # Range checks [0, 1]
        self.assertTrue(np.all(density >= 0.0))
        self.assertTrue(np.all(density <= 1.0))
        self.assertTrue(np.all(distance >= 0.0))
        self.assertTrue(np.all(distance <= 1.0))

        # Identity: distance = 1 - density
        np.testing.assert_allclose(density + distance, 1.0, rtol=1e-6)

    def test_density_boundary_conditions(self) -> None:
        phi = np.array([
            [1.0, 0.4],
            [0.4, 1.0],
        ])
        # Country exports all products
        M_all = np.array([[1, 1]], dtype=np.int64)
        dens_all = compute_density(M_all, phi)
        dist_all = compute_distance(M_all, phi, density=dens_all)
        np.testing.assert_allclose(dens_all, [[1.0, 1.0]])
        np.testing.assert_allclose(dist_all, [[0.0, 0.0]])

        # Country exports no products
        M_none = np.array([[0, 0]], dtype=np.int64)
        dens_none = compute_density(M_none, phi)
        dist_none = compute_distance(M_none, phi, density=dens_none)
        np.testing.assert_allclose(dens_none, [[0.0, 0.0]])
        np.testing.assert_allclose(dist_none, [[1.0, 1.0]])

    def test_density_dimension_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            compute_density(self.M, np.zeros((3, 3)))

    def test_compute_opportunity_gain(self) -> None:
        phi = compute_proximity(self.M)
        pci = np.array([1.5, 0.5, -0.5, -1.5])
        gain = compute_opportunity_gain(self.M, phi, pci)

        self.assertEqual(gain.shape, (3, 4))
        self.assertFalse(np.isnan(gain).any())

        # Mismatch in PCI length
        with self.assertRaises(ValueError):
            compute_opportunity_gain(self.M, phi, np.array([1.0, 2.0]))

    def test_analyze_network_topology_integration(self) -> None:
        pci = np.array([1.0, 0.5, -0.5, -1.0])
        results = analyze_network_topology(self.network, pci=pci)

        self.assertIsInstance(results, NetworkTopologyResults)
        self.assertEqual(results.year, 2000)
        self.assertEqual(results.proximity_df.shape, (4, 4))
        self.assertEqual(results.mst_df.shape, (4, 4))
        self.assertEqual(results.density_df.shape, (3, 4))
        self.assertEqual(results.distance_df.shape, (3, 4))
        self.assertIsNotNone(results.opportunity_gain_df)
        self.assertEqual(results.opportunity_gain_df.shape, (3, 4))

        # Check unexploited opportunities for C1:
        # C1 exports P1 and P2 (M_{C1, P1}=1, M_{C1, P2}=1)
        # Unexploited are P3 and P4
        unexp_df = results.get_unexploited_opportunities("C1", self.network, pci=pci)
        self.assertEqual(len(unexp_df), 2)
        self.assertListEqual(sorted(list(unexp_df["product"])), ["P3", "P4"])
        # Should be sorted ascending by distance
        self.assertTrue(unexp_df["distance"].is_monotonic_increasing)

        # Invalid country raises ValueError
        with self.assertRaises(ValueError):
            results.get_unexploited_opportunities("INVALID", self.network)

    def test_compute_mst_disconnected_graph(self) -> None:
        """Test compute_mst on disconnected graph; edge count must equal P - num_components."""
        # 5 products with 2 disjoint connected components: {0, 1} and {2, 3, 4}
        phi = np.array([
            [1.0, 0.8, 0.0, 0.0, 0.0],
            [0.8, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.7, 0.0],
            [0.0, 0.0, 0.7, 1.0, 0.9],
            [0.0, 0.0, 0.0, 0.9, 1.0],
        ], dtype=np.float64)

        n_comp = count_connected_components(phi)
        self.assertEqual(n_comp, 2)

        mst = compute_mst(phi)
        num_undirected_edges = int(np.count_nonzero(np.triu(mst, k=1)))
        P = phi.shape[0]

        # Spanning forest must have exactly P - K edges
        self.assertEqual(num_undirected_edges, P - n_comp)
        self.assertEqual(num_undirected_edges, 3)

        # Expected edges: (0, 1)=0.8, (2, 3)=0.7, (3, 4)=0.9
        self.assertAlmostEqual(mst[0, 1], 0.8)
        self.assertAlmostEqual(mst[2, 3], 0.7)
        self.assertAlmostEqual(mst[3, 4], 0.9)
        self.assertEqual(mst[1, 2], 0.0)

    def test_compute_opportunity_gain_analytical(self) -> None:
        """Test compute_opportunity_gain against step-by-step hand-calculated values.

        Setup:
            1 country, 2 products: C1 exports P0 (M=[1, 0]).
            phi = [[1.0, 0.5], [0.5, 1.0]] -> off-diagonal phi_off = [[0, .5], [.5, 0]]
            Column sums of phi_off = [0.5, 0.5]
            norm_phi = [[0, 1], [1, 0]]
            pci = [-1.0, 2.0]
            U = (1 - M) * pci = [0.0, 2.0]
            gain = U @ norm_phi.T (no self-term):
                P0: 0*0 + 2*1 = 2
                P1: 0*1 + 2*0 = 0
            With subtract_baseline: density_off = [0, 1]; baseline = density * pci = [0, 2]
                P0: 2 - 0 = 2
                P1: 0 - 2 = -2
        """
        M = np.array([[1, 0]], dtype=np.int64)
        phi = np.array([
            [1.0, 0.5],
            [0.5, 1.0],
        ], dtype=np.float64)
        pci = np.array([-1.0, 2.0], dtype=np.float64)

        gain = compute_opportunity_gain(M, phi, pci)
        np.testing.assert_allclose(gain, np.array([[2.0, 0.0]]), rtol=1e-7)

        gain_base = compute_opportunity_gain(M, phi, pci, subtract_baseline=True)
        np.testing.assert_allclose(gain_base, np.array([[2.0, -2.0]]), rtol=1e-7)

    def test_opportunity_gain_has_no_self_term(self) -> None:
        """A product's own PCI must not contribute to its own opportunity gain."""
        M = np.array([[0, 0, 0]], dtype=np.int64)
        phi = np.array([
            [1.0, 0.5, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 0.5, 1.0],
        ])
        pci_a = np.array([1.0, 0.0, 0.0])
        pci_b = np.array([5.0, 0.0, 0.0])
        gain_a = compute_opportunity_gain(M, phi, pci_a)
        gain_b = compute_opportunity_gain(M, phi, pci_b)
        # gain for product 0 depends only on PCI of products 1 and 2 (both 0)
        self.assertAlmostEqual(float(gain_a[0, 0]), 0.0)
        self.assertAlmostEqual(float(gain_b[0, 0]), 0.0)

    def test_density_excludes_diagonal_analytical(self) -> None:
        """Density denominators must exclude phi_pp = 1.

        phi = [[1, .5, .25], [.5, 1, .5], [.25, .5, 1]], M = [1, 0, 1]
        omega_0 = (M1*.5 + M2*.25) / (.5 + .25) = 0.25/0.75 = 1/3
        omega_1 = (M0*.5 + M2*.5) / (.5 + .5) = 1.0
        omega_2 = (M0*.25 + M1*.5) / (.25 + .5) = 0.25/0.75 = 1/3
        """
        phi = np.array([
            [1.0, 0.5, 0.25],
            [0.5, 1.0, 0.5],
            [0.25, 0.5, 1.0],
        ])
        M = np.array([[1, 0, 1]])
        density = compute_density(M, phi)
        np.testing.assert_allclose(density, [[0.25 / 0.75 * 1.0, 1.0, 0.25 / 0.75]], rtol=1e-9)

    def test_network_topology_float32(self) -> None:
        """Test that passing dtype=np.float32 produces float32 matrices for memory efficiency."""
        phi32 = compute_proximity(self.M, dtype=np.float32)
        self.assertEqual(phi32.dtype, np.float32)

        mst32 = compute_mst(phi32)
        self.assertEqual(mst32.dtype, np.float32)

        dens32 = compute_density(self.M, phi32, dtype=np.float32)
        self.assertEqual(dens32.dtype, np.float32)

        dist32 = compute_distance(self.M, phi32, density=dens32, dtype=np.float32)
        self.assertEqual(dist32.dtype, np.float32)

        pci = np.array([1.0, 0.5, -0.5, -1.0])
        gain32 = compute_opportunity_gain(self.M, phi32, pci, density=dens32, dtype=np.float32)
        self.assertEqual(gain32.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
