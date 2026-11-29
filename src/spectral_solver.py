"""Spectral decomposition solver for Economic Complexity (ECI & PCI).

This module solves the Economic Complexity Index (ECI) and Product Complexity Index (PCI)
from a single singular value decomposition (SVD) of the degree-normalized bipartite operator

    A = D_c^(-1/2) M D_p^(-1/2) = U Sigma V^T.

The country and product projections share the same non-zero spectrum
(``A A^T`` and ``A^T A`` have identical non-zero eigenvalues ``sigma_i^2``), so
``lambda_2 = sigma_2^2`` is a single quantity. ECI and PCI are the second singular
vectors mapped back to the random-walk (transition-matrix) eigenvectors:

    ECI ~ D_c^(-1/2) u_2,      PCI ~ D_p^(-1/2) v_2.

Signs are deterministically resolved (ECI positively correlated with diversity, PCI
positively correlated with the mean ECI of exporters), and vectors are Z-score standardized.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.matrix_builder import BipartiteNetwork


@dataclass(frozen=True)
class SpectralResults:
    """Container for spectral decomposition outputs.

    Attributes:
        eci: Z-scored Economic Complexity Index per country.
        pci: Z-scored Product Complexity Index per product.
        lambda2: Second-largest eigenvalue ``sigma_2^2`` of the normalized operator. It is
            shared by the country and product projections (spectral duality).
        countries: Country labels.
        products: Product labels.
        year: Optional analysis year.
    """

    eci: np.ndarray
    pci: np.ndarray
    lambda2: float
    countries: list[str]
    products: list[Any]
    year: int | None = None

    @property
    def lambda2_country(self) -> float:
        """Alias of :attr:`lambda2` (country projection)."""
        return self.lambda2

    @property
    def eci_series(self) -> pd.Series:
        """ECI scores indexed by country codes."""
        return pd.Series(self.eci, index=self.countries, name="ECI")

    @property
    def pci_series(self) -> pd.Series:
        """PCI scores indexed by product codes."""
        return pd.Series(self.pci, index=self.products, name="PCI")


def build_normalized_bipartite_operator(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
) -> np.ndarray:
    """Construct normalized bipartite matrix A = D_c^(-1/2) M D_p^(-1/2).

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country diversity vector of shape (C,).
        ubiquity: Product ubiquity vector of shape (P,).

    Returns:
        Matrix A of shape (C, P) with dtype np.float64.

    Raises:
        ValueError: If diversity or ubiquity contains non-positive values.
    """
    if np.any(diversity <= 0) or np.any(ubiquity <= 0):
        raise ValueError(
            "Diversity and ubiquity vectors must be strictly positive. "
            "Ensure isolated nodes have been pruned."
        )

    inv_sqrt_kc = 1.0 / np.sqrt(diversity.astype(np.float64))
    inv_sqrt_kp = 1.0 / np.sqrt(ubiquity.astype(np.float64))

    # A_cp = M_cp / sqrt(k_c * k_p)
    return inv_sqrt_kc[:, None] * M.astype(np.float64) * inv_sqrt_kp[None, :]


def build_similarity_matrix(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
) -> np.ndarray:
    """Construct symmetric positive semi-definite country matrix S.

    S = D_c^(-1/2) M D_p^(-1) M^T D_c^(-1/2) = A A^T
    where A = D_c^(-1/2) M D_p^(-1/2).

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country diversity vector of shape (C,).
        ubiquity: Product ubiquity vector of shape (P,).

    Returns:
        Symmetric matrix S of shape (C, C).
    """
    A = build_normalized_bipartite_operator(M, diversity, ubiquity)
    return np.dot(A, A.T)


def build_product_similarity_matrix(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
) -> np.ndarray:
    """Construct symmetric positive semi-definite product matrix S_p.

    S_p = D_p^(-1/2) M^T D_c^(-1) M D_p^(-1/2) = A^T A
    where A = D_c^(-1/2) M D_p^(-1/2).

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country diversity vector of shape (C,).
        ubiquity: Product ubiquity vector of shape (P,).

    Returns:
        Symmetric matrix S_p of shape (P, P).
    """
    A = build_normalized_bipartite_operator(M, diversity, ubiquity)
    return np.dot(A.T, A)


def bipartite_component_labels(M: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Label connected components of the bipartite country-product graph.

    Args:
        M: Binary adjacency matrix of shape (C, P).

    Returns:
        Tuple ``(n_components, country_labels, product_labels)``.
    """
    C, P = M.shape
    biadjacency = csr_matrix((M > 0).astype(np.int8))
    n_components, labels = connected_components(
        csr_matrix(
            _bipartite_adjacency(biadjacency, C, P),
        ),
        directed=False,
    )
    return int(n_components), labels[:C], labels[C:]


def _bipartite_adjacency(biadjacency: csr_matrix, C: int, P: int) -> csr_matrix:
    """Assemble the symmetric (C+P) x (C+P) adjacency of a bipartite graph."""
    from scipy.sparse import bmat

    return bmat([[None, biadjacency], [biadjacency.T, None]], format="csr")  # type: ignore[no-any-return]


def _singular_decomposition(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
    check_connectivity: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return raw (unsigned, unstandardized) transition eigenvectors and lambda_2.

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country degrees of shape (C,).
        ubiquity: Product degrees of shape (P,).
        check_connectivity: Warn if the bipartite graph is disconnected or the trivial
            eigenvalue deviates from 1.

    Returns:
        Tuple ``(v2, w2, lambda2)`` with ``v2 = D_c^(-1/2) u_2``, ``w2 = D_p^(-1/2) v_2``
        and ``lambda2 = sigma_2^2``.

    Raises:
        ValueError: If fewer than 2 countries or fewer than 2 products are present.
    """
    C, P = M.shape
    if C < 2:
        raise ValueError(f"Need at least 2 countries to solve spectrum, found C={C}.")
    if P < 2:
        raise ValueError(f"Need at least 2 products to solve spectrum, found P={P}.")

    A = build_normalized_bipartite_operator(M, diversity, ubiquity)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    if check_connectivity:
        n_comp, _, _ = bipartite_component_labels(M)
        if n_comp > 1:
            warnings.warn(
                f"Bipartite graph has {n_comp} connected components; lambda_2 = 1 and the "
                "second singular vector is not unique. Consider largest_component_only=True.",
                UserWarning,
                stacklevel=3,
            )
        elif abs(float(s[0]) ** 2 - 1.0) > 1e-8:
            warnings.warn(
                f"Trivial eigenvalue deviates from 1 (sigma_1^2 = {float(s[0]) ** 2:.12f}).",
                UserWarning,
                stacklevel=3,
            )

    lambda2 = float(s[1] ** 2)
    v2 = U[:, 1] / np.sqrt(diversity.astype(np.float64))
    w2 = Vt[1, :] / np.sqrt(ubiquity.astype(np.float64))
    return v2, w2, lambda2


def _standardize(x: np.ndarray) -> np.ndarray:
    """Z-score standardize with population standard deviation."""
    std = float(np.std(x))
    if std > 0:
        return (x - np.mean(x)) / std
    return np.zeros_like(x)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation returning 0.0 for undefined values."""
    corr = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def compute_eci(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute Economic Complexity Index (ECI) via SVD of the normalized operator.

    Steps:
        1. Form A = D_c^(-1/2) M D_p^(-1/2) and compute its SVD.
        2. Take the left singular vector u_2 (second-largest singular value).
        3. Map back to the transition eigenvector: v_2 = D_c^(-1/2) u_2.
        4. Resolve sign ambiguity by enforcing positive correlation with diversity.
        5. Apply Z-score standardization.

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country degrees of shape (C,).
        ubiquity: Product degrees of shape (P,).

    Returns:
        Tuple of (eci_vector, lambda_2) with ``lambda_2 = sigma_2^2``.

    Raises:
        ValueError: If fewer than 2 countries or 2 products are present.
    """
    v2, _, lambda2 = _singular_decomposition(M, diversity, ubiquity)

    if _safe_corr(v2, diversity) < 0:
        v2 = -v2

    return _standardize(v2), lambda2


def compute_pci(
    M: np.ndarray,
    diversity: np.ndarray,
    ubiquity: np.ndarray,
    eci: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute Product Complexity Index (PCI) via SVD of the normalized operator.

    Steps:
        1. Form A = D_c^(-1/2) M D_p^(-1/2) and compute its SVD.
        2. Take the right singular vector v_2 (second-largest singular value).
        3. Map back to the transition eigenvector: w_2 = D_p^(-1/2) v_2.
        4. Resolve sign ambiguity: align with the average ECI of exporting countries
        (or average diversity if ECI is not supplied).
        5. Apply Z-score standardization.

    Args:
        M: Binary adjacency matrix of shape (C, P).
        diversity: Country degrees of shape (C,).
        ubiquity: Product degrees of shape (P,).
        eci: Optional ECI vector for sign alignment.

    Returns:
        Tuple of (pci_vector, lambda_2) with ``lambda_2 = sigma_2^2``.

    Raises:
        ValueError: If fewer than 2 countries or 2 products are present.
    """
    _, w2, lambda2 = _singular_decomposition(M, diversity, ubiquity)

    reference = eci if eci is not None else diversity
    target_reference = np.dot(M.T, reference) / ubiquity

    if _safe_corr(w2, target_reference) < 0:
        w2 = -w2

    return _standardize(w2), lambda2


def solve_spectral_complexity(
    network: BipartiteNetwork,
    largest_component_only: bool = False,
) -> SpectralResults:
    """Solve ECI and PCI simultaneously from a BipartiteNetwork instance.

    A single SVD is shared by both projections.

    Args:
        network: Cleaned, pruned BipartiteNetwork instance.
        largest_component_only: If True, restrict the solve to the largest connected
            component of the bipartite graph (nodes outside it are dropped from the results).

    Returns:
        SpectralResults containing ECI, PCI, lambda_2, and entity labels.
    """
    M = network.M
    countries = list(network.countries)
    products = list(network.products)

    if largest_component_only:
        n_comp, c_lab, p_lab = bipartite_component_labels(M)
        if n_comp > 1:
            all_labels = np.concatenate([c_lab, p_lab])
            largest = int(np.argmax(np.bincount(all_labels)))
            c_keep = c_lab == largest
            p_keep = p_lab == largest
            M = M[np.ix_(c_keep, p_keep)]
            countries = [c for c, k in zip(countries, c_keep) if k]
            products = [p for p, k in zip(products, p_keep) if k]

    diversity = M.sum(axis=1)
    ubiquity = M.sum(axis=0)

    v2, w2, lambda2 = _singular_decomposition(M, diversity, ubiquity)

    if _safe_corr(v2, diversity) < 0:
        v2 = -v2
        w2 = -w2  # keep (v2, w2) a consistent singular pair
    eci = _standardize(v2)

    # PCI sign: positively aligned with mean ECI of exporters
    target_reference = np.dot(M.T, eci) / ubiquity
    if _safe_corr(w2, target_reference) < 0:
        w2 = -w2
    pci = _standardize(w2)

    return SpectralResults(
        eci=eci,
        pci=pci,
        lambda2=lambda2,
        countries=countries,
        products=products,
        year=network.year,
    )
