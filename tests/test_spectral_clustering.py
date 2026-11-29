"""Unit tests for spectral_clustering module."""

import unittest

import numpy as np

from src.spectral_clustering import (
    BipartiteCoClusteringResults,
    SpectralClusteringResults,
    bipartite_spectral_coclustering,
    compute_eigengap_k,
    compute_fiedler_vector,
    compute_modularity,
    compute_normalized_laplacian,
    compute_unnormalized_laplacian,
    recursive_fiedler_bipartitioning,
    spectral_clustering,
    sweep_cut,
)


class TestSpectralClustering(unittest.TestCase):
    """Test suite for spectral graph partitioning and clustering."""

    def setUp(self) -> None:
        # Construct a 2-clique barbell graph (two triangles connected by a single bridge edge)
        # Nodes 0, 1, 2 form Clique A
        # Nodes 3, 4, 5 form Clique B
        # Bridge between 2 and 3
        self.barbell_W = np.array([
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        ], dtype=np.float64)

    def test_unnormalized_laplacian(self) -> None:
        L = compute_unnormalized_laplacian(self.barbell_W)
        self.assertEqual(L.shape, (6, 6))
        # Fundamental property: L * 1 = 0 (row sums are 0)
        ones = np.ones(6)
        np.testing.assert_allclose(L @ ones, np.zeros(6), atol=1e-12)
        # Symmetry
        np.testing.assert_allclose(L, L.T, atol=1e-12)

    def test_normalized_laplacian_symmetric(self) -> None:
        L_sym = compute_normalized_laplacian(self.barbell_W, kind="symmetric")
        self.assertEqual(L_sym.shape, (6, 6))
        # Symmetry
        np.testing.assert_allclose(L_sym, L_sym.T, atol=1e-12)
        # Trivial eigenvector is D^(1/2) * 1 with eigenvalue 0
        degrees = np.sum(self.barbell_W, axis=1)
        v0 = np.sqrt(degrees)
        np.testing.assert_allclose(L_sym @ v0, np.zeros(6), atol=1e-12)

    def test_normalized_laplacian_random_walk(self) -> None:
        L_rw = compute_normalized_laplacian(self.barbell_W, kind="random_walk")
        self.assertEqual(L_rw.shape, (6, 6))
        # L_rw * 1 = 0
        ones = np.ones(6)
        np.testing.assert_allclose(L_rw @ ones, np.zeros(6), atol=1e-12)

    def test_fiedler_vector_and_sweep_cut(self) -> None:
        lambda2, fiedler = compute_fiedler_vector(self.barbell_W, normalized=True)
        # Algebraic connectivity must be positive for a connected graph
        self.assertGreater(lambda2, 0.0)
        self.assertEqual(len(fiedler), 6)

        # Cheeger sweep-cut should cleanly separate {0, 1, 2} from {3, 4, 5}
        mask, conductance = sweep_cut(self.barbell_W, fiedler)
        self.assertGreater(conductance, 0.0)

        set_a = set(np.where(mask)[0])
        set_b = set(np.where(~mask)[0])
        expected_a = {0, 1, 2}
        expected_b = {3, 4, 5}
        self.assertTrue(
            (set_a == expected_a and set_b == expected_b)
            or (set_a == expected_b and set_b == expected_a)
        )

    def test_spectral_clustering_multiway(self) -> None:
        # Create a 3-cluster block-structured affinity matrix
        block1 = np.ones((4, 4))
        block2 = np.ones((4, 4))
        block3 = np.ones((4, 4))

        W = np.zeros((12, 12))
        W[0:4, 0:4] = block1
        W[4:8, 4:8] = block2
        W[8:12, 8:12] = block3
        # Weak inter-cluster edges
        W[3, 4] = W[4, 3] = 0.1
        W[7, 8] = W[8, 7] = 0.1
        np.fill_diagonal(W, 0.0)

        names = [f"N{i}" for i in range(12)]
        res = spectral_clustering(W, n_clusters=3, names=names, seed=42)

        self.assertIsInstance(res, SpectralClusteringResults)
        self.assertEqual(len(res.labels), 12)
        self.assertEqual(res.num_clusters, 3)
        self.assertGreater(res.modularity, 0.4)

        # Check that nodes within the same block share identical cluster label
        self.assertEqual(res.labels[0], res.labels[1])
        self.assertEqual(res.labels[1], res.labels[2])
        self.assertEqual(res.labels[4], res.labels[5])
        self.assertEqual(res.labels[8], res.labels[9])
        self.assertNotEqual(res.labels[0], res.labels[4])
        self.assertNotEqual(res.labels[4], res.labels[8])

        # Cluster map property
        self.assertIn("N0", res.cluster_map)

    def test_bipartite_spectral_coclustering(self) -> None:
        # Bipartite network with 2 separate components
        # Countries C0, C1 export P0, P1
        # Countries C2, C3 export P2, P3
        M = np.array([
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ], dtype=np.float64)

        res = bipartite_spectral_coclustering(
            M,
            n_clusters=2,
            row_names=["C0", "C1", "C2", "C3"],
            col_names=["P0", "P1", "P2", "P3"],
            seed=42,
        )

        self.assertIsInstance(res, BipartiteCoClusteringResults)
        # Rows C0, C1 should be in same cluster, C2, C3 in another
        self.assertEqual(res.row_labels[0], res.row_labels[1])
        self.assertEqual(res.row_labels[2], res.row_labels[3])
        self.assertNotEqual(res.row_labels[0], res.row_labels[2])

        # Columns P0, P1 should be in same cluster, P2, P3 in another
        self.assertEqual(res.col_labels[0], res.col_labels[1])
        self.assertEqual(res.col_labels[2], res.col_labels[3])
        self.assertNotEqual(res.col_labels[0], res.col_labels[2])

    def test_modularity_computation(self) -> None:
        # Perfect 2-cluster graph
        W = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        labels = np.array([0, 0, 1, 1])
        q = compute_modularity(W, labels)
        self.assertAlmostEqual(q, 0.5)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_unnormalized_laplacian(np.ones((3, 4)))

        with self.assertRaises(ValueError):
            compute_normalized_laplacian(np.ones((3, 3)), kind="invalid")  # type: ignore

        with self.assertRaises(ValueError):
            spectral_clustering(np.ones((4, 4)), n_clusters=10)

    def test_compute_eigengap_k(self) -> None:
        # Barbell graph has 2 distinct communities
        k_star, eigvals, gaps = compute_eigengap_k(self.barbell_W, max_k=4)
        self.assertGreaterEqual(k_star, 2)
        self.assertEqual(len(eigvals), 5)
        self.assertEqual(len(gaps), 4)
        self.assertGreater(gaps[0], 0.0)

    def test_recursive_fiedler_bipartitioning(self) -> None:
        labels = recursive_fiedler_bipartitioning(self.barbell_W, max_depth=2, conductance_threshold=0.8)
        self.assertEqual(len(labels), 6)
        # Clique A (0, 1, 2) should be separated from Clique B (3, 4, 5)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[3], labels[4])
        self.assertNotEqual(labels[0], labels[3])


if __name__ == "__main__":
    unittest.main()
