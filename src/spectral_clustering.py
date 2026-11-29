"""Spectral graph partitioning and clustering module for Economic Complexity.

This module provides tools for:
- Computing unnormalized, symmetric normalized, and random-walk graph Laplacians.
- Algebraic connectivity and Fiedler vector spectral bipartitioning (Cheeger sweep-cut).
- Multi-way spectral clustering (Ng-Jordan-Weiss formulation) with modularity metrics.
- Bipartite spectral co-clustering (Dhillon formulation) for simultaneous country-product partitioning.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy import linalg
from scipy.cluster.vq import kmeans2


@dataclass(frozen=True)
class SpectralClusteringResults:
    """Container for multi-way spectral clustering outputs."""

    labels: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    modularity: float
    num_clusters: int
    names: list[Any] | None = None

    @property
    def cluster_map(self) -> dict[Any, int]:
        """Dictionary mapping entity names/indices to cluster IDs."""
        if self.names is not None:
            return {name: int(lbl) for name, lbl in zip(self.names, self.labels)}
        return {idx: int(lbl) for idx, lbl in enumerate(self.labels)}


@dataclass(frozen=True)
class BipartiteCoClusteringResults:
    """Container for bipartite co-clustering (Dhillon formulation) outputs."""

    row_labels: np.ndarray
    col_labels: np.ndarray
    singular_values: np.ndarray
    row_names: list[Any] | None = None
    col_names: list[Any] | None = None
    num_clusters: int = 2

    @property
    def row_cluster_map(self) -> dict[Any, int]:
        """Mapping from row names/indices to cluster IDs."""
        if self.row_names is not None:
            return {name: int(lbl) for name, lbl in zip(self.row_names, self.row_labels)}
        return {idx: int(lbl) for idx, lbl in enumerate(self.row_labels)}

    @property
    def col_cluster_map(self) -> dict[Any, int]:
        """Mapping from column names/indices to cluster IDs."""
        if self.col_names is not None:
            return {name: int(lbl) for name, lbl in zip(self.col_names, self.col_labels)}
        return {idx: int(lbl) for idx, lbl in enumerate(self.col_labels)}


def _prepare_affinity(W: np.ndarray, drop_self_loops: bool = True) -> np.ndarray:
    """Return a float copy of the affinity matrix, optionally with self-loops removed.

    Fiedler vectors, normalized Laplacians, and the Cheeger sweep-cut must all operate on the
    *same* graph. ``sweep_cut`` ignores the diagonal of ``W``, so spectral routines drop it by
    default; otherwise a large diagonal (e.g. ``S = A A^T``) would enter the degrees used by
    the Laplacian but not the conductance evaluation.

    Args:
        W: Affinity matrix of shape (N, N).
        drop_self_loops: Zero the diagonal if True.

    Returns:
        Prepared affinity matrix (a copy when the diagonal is modified).
    """
    W_prep = np.asarray(W, dtype=np.float64)
    if drop_self_loops:
        W_prep = W_prep.copy()
        np.fill_diagonal(W_prep, 0.0)
    return W_prep


def compute_unnormalized_laplacian(W: np.ndarray) -> np.ndarray:
    """Compute the unnormalized graph Laplacian L = D - W.

    Args:
        W: Symmetric affinity/adjacency matrix of shape (N, N).

    Returns:
        Unnormalized graph Laplacian matrix of shape (N, N).

    Raises:
        ValueError: If W is not a 2D square matrix.
    """
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Affinity matrix W must be 2D square, got shape {W.shape}")

    degrees = np.sum(W, axis=1)
    return np.diag(degrees) - W


def compute_normalized_laplacian(
    W: np.ndarray,
    kind: Literal["symmetric", "random_walk"] = "symmetric",
) -> np.ndarray:
    """Compute normalized graph Laplacian (Symmetric or Random-Walk).

    - Symmetric: L_sym = D^(-1/2) L D^(-1/2) = I - D^(-1/2) W D^(-1/2)
    - Random-Walk: L_rw = D^(-1) L = I - D^(-1) W

    Args:
        W: Symmetric affinity/adjacency matrix of shape (N, N).
        kind: Type of normalized Laplacian ('symmetric' or 'random_walk').

    Returns:
        Normalized Laplacian matrix of shape (N, N).

    Raises:
        ValueError: If W is not square or kind is unrecognized.
    """
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Affinity matrix W must be 2D square, got shape {W.shape}")

    degrees = np.sum(W, axis=1).astype(np.float64)
    n = W.shape[0]

    if kind == "symmetric":
        inv_sqrt_deg = np.zeros(n, dtype=np.float64)
        pos = degrees > 0
        inv_sqrt_deg[pos] = 1.0 / np.sqrt(degrees[pos])
        # W_norm = D^(-1/2) W D^(-1/2) using elementwise broadcasting
        W_norm = (W * inv_sqrt_deg[:, None]) * inv_sqrt_deg[None, :]
        return np.eye(n, dtype=np.float64) - W_norm

    if kind == "random_walk":
        inv_deg = np.zeros(n, dtype=np.float64)
        pos = degrees > 0
        inv_deg[pos] = 1.0 / degrees[pos]
        # W_norm = D^(-1) W using row broadcasting
        W_norm = W * inv_deg[:, None]
        return np.eye(n, dtype=np.float64) - W_norm

    raise ValueError(f"Unrecognized Laplacian kind: '{kind}'. Expected 'symmetric' or 'random_walk'.")


def compute_fiedler_vector(
    W: np.ndarray,
    normalized: bool = True,
    drop_self_loops: bool = True,
) -> tuple[float, np.ndarray]:
    """Compute the algebraic connectivity (lambda_2) and Fiedler vector of a graph.

    Args:
        W: Symmetric affinity matrix of shape (N, N).
        normalized: Whether to use symmetric normalized Laplacian (default True).
        drop_self_loops: Ignore the diagonal of W (default True), so that the Fiedler vector
            and the Cheeger sweep-cut (which ignores self-loops) act on the same graph.

    Returns:
        Tuple of (lambda_2, fiedler_vector).

    Raises:
        ValueError: If graph has fewer than 2 nodes.
    """
    n = W.shape[0]
    if n < 2:
        raise ValueError(f"Graph must have at least 2 nodes, got {n}")

    W = _prepare_affinity(W, drop_self_loops)

    if normalized:
        L_sym = compute_normalized_laplacian(W, kind="symmetric")
        eigvals, eigvecs = linalg.eigh(L_sym)
        idx = np.argsort(eigvals)
        lambda2 = float(eigvals[idx[1]])
        u2 = eigvecs[:, idx[1]]

        # Map back to generalized eigenproblem: v2 = D^(-1/2) u2
        degrees = np.sum(W, axis=1).astype(np.float64)
        inv_sqrt = np.zeros(n, dtype=np.float64)
        pos = degrees > 0
        inv_sqrt[pos] = 1.0 / np.sqrt(degrees[pos])
        fiedler = inv_sqrt * u2
    else:
        L = compute_unnormalized_laplacian(W)
        eigvals, eigvecs = linalg.eigh(L)
        idx = np.argsort(eigvals)
        lambda2 = float(eigvals[idx[1]])
        fiedler = eigvecs[:, idx[1]]

    # Ensure deterministic sign (positive sum)
    if np.sum(fiedler) < 0:
        fiedler = -fiedler

    return lambda2, fiedler


def sweep_cut(
    W: np.ndarray,
    fiedler_vector: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Execute Cheeger sweep-cut to find the optimal spectral bipartition minimizing Conductance.

    Conductance: Phi(S) = cut(S, S_bar) / min(vol(S), vol(S_bar))

    Args:
        W: Symmetric non-negative affinity matrix of shape (N, N).
        fiedler_vector: Fiedler eigenvector of shape (N,).

    Returns:
        Tuple of (partition_mask, min_conductance), where partition_mask is a boolean array
        of shape (N,) with True for partition A and False for partition B.

    Raises:
        ValueError: If dimensions mismatch or graph has fewer than 2 nodes.
    """
    n = W.shape[0]
    if len(fiedler_vector) != n:
        raise ValueError(f"Dimension mismatch: W is {n}x{n}, but fiedler_vector has len {len(fiedler_vector)}")

    # Zero out diagonal to ensure self-loops do not distort cut calculation
    W_clean = W.copy()
    np.fill_diagonal(W_clean, 0.0)

    degrees = np.sum(W_clean, axis=1).astype(np.float64)
    total_vol = float(np.sum(degrees))
    if total_vol <= 0:
        return np.zeros(n, dtype=bool), 0.0

    # Sort vertices according to Fiedler vector ordering
    order = np.argsort(fiedler_vector)

    best_conductance = float("inf")
    best_split_idx = 0

    cur_vol = 0.0
    cur_cut = 0.0
    in_set = np.zeros(n, dtype=bool)

    # Sweep through the ordering
    for i in range(n - 1):
        u = order[i]
        in_set[u] = True
        cur_vol += degrees[u]

        # Vectorized cut update:
        # Delta cut = degrees[u] - 2 * sum_{v in in_set} W_clean[u, v]
        cur_cut += degrees[u] - 2.0 * float(np.sum(W_clean[u, in_set]))

        vol_comp = total_vol - cur_vol
        denom = min(cur_vol, vol_comp)
        if denom > 0:
            cond = cur_cut / denom
            if cond < best_conductance:
                best_conductance = cond
                best_split_idx = i

    partition_mask = np.zeros(n, dtype=bool)
    partition_mask[order[: best_split_idx + 1]] = True

    return partition_mask, max(0.0, float(best_conductance))


def compute_modularity(W: np.ndarray, labels: np.ndarray) -> float:
    """Compute Newman-Girvan modularity Q for a partitioned graph.

    Q = (1 / 2m) * sum_ij (A_ij - (k_i * k_j) / 2m) * delta(c_i, c_j)

    Follows Newman's self-loop convention: a self-loop of weight w contributes 2w to its
    node's degree and A_ii = 2w, i.e. ``A = W + diag(diag(W))`` (identical to
    ``networkx.community.modularity``). For graphs without self-loops A = W.

    Args:
        W: Symmetric affinity/weight matrix of shape (N, N).
        labels: Integer cluster assignments of shape (N,).

    Returns:
        Modularity score Q in range [-0.5, 1.0].
    """
    W = np.asarray(W, dtype=np.float64)
    A = W + np.diag(np.diag(W))
    degrees = np.sum(A, axis=1)
    two_m = float(np.sum(degrees))
    if two_m <= 0:
        return 0.0

    # Mask for delta(c_i, c_j)
    same_cluster = labels[:, None] == labels[None, :]
    expected = np.outer(degrees, degrees) / two_m
    B = A - expected
    return float(np.sum(B * same_cluster) / two_m)


def spectral_clustering(
    W: np.ndarray,
    n_clusters: int,
    names: Sequence[Any] | None = None,
    seed: int | None = 42,
    drop_self_loops: bool = True,
) -> SpectralClusteringResults:
    """Execute multi-way spectral clustering (Ng-Jordan-Weiss formulation).

    1. Construct symmetric normalized Laplacian L_sym = I - D^(-1/2) W D^(-1/2).
    2. Compute the k eigenvectors corresponding to the k smallest eigenvalues.
    3. Row-normalize the embedding matrix to unit sphere: Y_ij = U_ij / ||U_i*||_2.
    4. Cluster rows using k-means algorithm.

    Args:
        W: Symmetric affinity matrix of shape (N, N).
        n_clusters: Number of clusters K (>= 2).
        names: Optional sequence of node names/identifiers of length N.
        seed: Random seed for k-means initialization.
        drop_self_loops: Ignore the diagonal of W (default True), consistent with the
            Fiedler / sweep-cut routines.

    Returns:
        SpectralClusteringResults dataclass containing labels, eigenvalues, eigenvectors, and modularity.

    Raises:
        ValueError: If inputs are invalid or n_clusters is out of bounds.
    """
    n = W.shape[0]
    if n_clusters < 2 or n_clusters > n:
        raise ValueError(f"n_clusters must be between 2 and {n}, got {n_clusters}")

    if names is not None and len(names) != n:
        raise ValueError(f"Length of names ({len(names)}) must match matrix dimension ({n})")

    W = _prepare_affinity(W, drop_self_loops)

    # Symmetric normalized Laplacian
    L_sym = compute_normalized_laplacian(W, kind="symmetric")

    # Eigendecomposition: smallest eigenvalues
    eigvals, eigvecs = linalg.eigh(L_sym)
    idx = np.argsort(eigvals)

    selected_eigvals = eigvals[idx[:n_clusters]]
    U = eigvecs[:, idx[:n_clusters]]

    # Row normalization to unit sphere
    row_norms = np.linalg.norm(U, axis=1, keepdims=True)
    row_norms[row_norms == 0] = 1.0
    Y = U / row_norms

    # Isolated RNG k-means on normalized spectral coordinates
    _, labels = kmeans2(Y, k=n_clusters, minit="++", iter=100, seed=seed)
    labels = labels.astype(np.int64)

    # Compute modularity of the clustering
    modularity = compute_modularity(W, labels)

    return SpectralClusteringResults(
        labels=labels,
        eigenvalues=selected_eigvals,
        eigenvectors=U,
        modularity=modularity,
        num_clusters=n_clusters,
        names=list(names) if names is not None else None,
    )


def bipartite_spectral_coclustering(
    M: np.ndarray,
    n_clusters: int = 2,
    row_names: Sequence[Any] | None = None,
    col_names: Sequence[Any] | None = None,
    seed: int | None = 42,
    normalize_embedding: bool = False,
) -> BipartiteCoClusteringResults:
    """Execute spectral co-clustering on bipartite network (Dhillon formulation).

    Partitions rows (countries) and columns (products) simultaneously by computing the SVD
    of the normalized bipartite matrix A_n = D_r^(-1/2) M D_c^(-1/2).

    Args:
        M: Binary or weighted bipartite matrix of shape (R, C).
        n_clusters: Number of co-clusters K (default 2).
        row_names: Optional row entity identifiers.
        col_names: Optional column entity identifiers.
        seed: Random seed for k-means.
        normalize_embedding: Row-normalize the joint embedding to the unit sphere before
            k-means (NJW-style). Default False reproduces Dhillon's original algorithm; for
            K = 2 the normalized variant degenerates to a sign cut.

    Returns:
        BipartiteCoClusteringResults with simultaneous row and column partition labels.

    Raises:
        ValueError: If matrix dimensions or cluster count are invalid.
    """
    R, C = M.shape
    if R < 2 or C < 2:
        raise ValueError(f"Bipartite matrix must be at least 2x2, got {R}x{C}")

    row_deg = np.sum(M, axis=1).astype(np.float64)
    col_deg = np.sum(M, axis=0).astype(np.float64)

    if np.any(row_deg <= 0) or np.any(col_deg <= 0):
        raise ValueError("Bipartite matrix cannot have isolated nodes (degree <= 0). Prune first.")

    inv_sqrt_r = 1.0 / np.sqrt(row_deg)
    inv_sqrt_c = 1.0 / np.sqrt(col_deg)

    # A_n = D_r^(-1/2) M D_c^(-1/2)
    A_n = (M.astype(np.float64) * inv_sqrt_r[:, None]) * inv_sqrt_c[None, :]

    # SVD
    U, s, Vt = linalg.svd(A_n, full_matrices=False)
    V = Vt.T

    # To partition into K clusters, use ceil(log2(K)) non-trivial singular vectors
    ell = max(1, int(math.ceil(math.log2(n_clusters))))
    # SVD singular vectors start from index 1 (index 0 is trivial constant vector)
    U_sub = U[:, 1 : ell + 1] * inv_sqrt_r[:, None]
    V_sub = V[:, 1 : ell + 1] * inv_sqrt_c[:, None]

    # Joint embedding Z = [D_r^(-1/2) U ; D_c^(-1/2) V] (Dhillon, 2001)
    Z = np.vstack([U_sub, V_sub])
    if normalize_embedding:
        # Optional NJW-style projection onto the unit sphere. For K = 2 (ell = 1) this
        # collapses the embedding to +/-1 (pure sign cut), discarding magnitudes.
        z_norms = np.linalg.norm(Z, axis=1, keepdims=True)
        z_norms[z_norms == 0] = 1.0
        Z = Z / z_norms

    # Isolated RNG k-means on the joint embedding
    _, joint_labels = kmeans2(Z, k=n_clusters, minit="++", iter=100, seed=seed)

    row_labels = joint_labels[:R].astype(np.int64)
    col_labels = joint_labels[R:].astype(np.int64)

    return BipartiteCoClusteringResults(
        row_labels=row_labels,
        col_labels=col_labels,
        singular_values=s,
        row_names=list(row_names) if row_names is not None else None,
        col_names=list(col_names) if col_names is not None else None,
        num_clusters=n_clusters,
    )


def compute_eigengap_k(
    W: np.ndarray,
    max_k: int = 20,
    drop_self_loops: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute the optimal cluster count k* using the eigengap heuristic on L_sym.

    Computes eigenvalues lambda_1 <= lambda_2 <= ... <= lambda_{max_k + 1} of L_sym,
    calculates eigengaps delta_k = lambda_{k+1} - lambda_k for k >= 2,
    and returns k* = argmax_{2 <= k <= max_k} delta_k.

    Args:
        W: Symmetric affinity matrix of shape (N, N).
        max_k: Maximum number of clusters to evaluate (default 20).
        drop_self_loops: Ignore the diagonal of W (default True).

    Returns:
        Tuple of (k_star, eigenvalues, eigengaps), where:
        - k_star: Optimal cluster count k* >= 2 maximizing the spectral gap.
        - eigenvalues: 1D array of the smallest eigenvalues of length min(max_k + 1, N).
        - eigengaps: 1D array of differences delta_k = lambda_{k+1} - lambda_k.
    """
    n = W.shape[0]
    if n < 3:
        return 2, np.zeros(n), np.zeros(max(0, n - 1))

    L_sym = compute_normalized_laplacian(_prepare_affinity(W, drop_self_loops), kind="symmetric")
    eigvals = np.sort(linalg.eigvalsh(L_sym))

    eval_k = min(max_k, n - 1)
    sub_eigvals = eigvals[: eval_k + 1]
    gaps = np.diff(sub_eigvals)

    if len(gaps) >= 2:
        k_star = int(np.argmax(gaps[1:]) + 2)
    else:
        k_star = 2

    return k_star, sub_eigvals, gaps


def recursive_fiedler_bipartitioning(
    W: np.ndarray,
    max_depth: int = 4,
    conductance_threshold: float = 0.5,
    min_cluster_size: int = 2,
) -> np.ndarray:
    """Recursively partition a graph using Fiedler vector Cheeger sweep-cuts.

    A hierarchical bipartitioning procedure that splits a cluster if its Cheeger
    conductance is below conductance_threshold and recursion depth < max_depth.

    Args:
        W: Symmetric affinity matrix of shape (N, N).
        max_depth: Maximum recursion tree depth (default 4, up to 2^4 = 16 clusters).
        conductance_threshold: Conductance cutoff; stops splitting if min conductance >= threshold.
        min_cluster_size: Minimum node count required to attempt a split (default 2).

    Returns:
        Array of integer cluster labels of shape (N,) in range [0, K-1].
    """
    n = W.shape[0]
    labels = np.zeros(n, dtype=np.int64)
    next_label = [0]

    def _partition_subgraph(indices: np.ndarray, depth: int) -> None:
        if len(indices) < min_cluster_size or depth >= max_depth:
            labels[indices] = next_label[0]
            next_label[0] += 1
            return

        W_sub = _prepare_affinity(W[np.ix_(indices, indices)], drop_self_loops=True)
        degrees = np.sum(W_sub, axis=1)
        if np.any(degrees <= 0) or np.sum(degrees) <= 0:
            labels[indices] = next_label[0]
            next_label[0] += 1
            return

        try:
            _, fiedler = compute_fiedler_vector(W_sub, normalized=True)
            mask, cond = sweep_cut(W_sub, fiedler)
        except (np.linalg.LinAlgError, linalg.LinAlgError, ValueError) as exc:
            warnings.warn(
                f"Fiedler bipartitioning stopped for a subgraph of {len(indices)} nodes: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            labels[indices] = next_label[0]
            next_label[0] += 1
            return

        n_left = int(np.sum(mask))
        n_right = len(indices) - n_left
        if cond >= conductance_threshold or n_left == 0 or n_right == 0:
            labels[indices] = next_label[0]
            next_label[0] += 1
            return

        _partition_subgraph(indices[mask], depth + 1)
        _partition_subgraph(indices[~mask], depth + 1)

    all_indices = np.arange(n)
    _partition_subgraph(all_indices, depth=0)
    return labels
