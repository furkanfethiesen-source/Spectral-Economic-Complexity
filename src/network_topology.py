"""Product Space topology and proximity network for Economic Complexity.

This module provides tools to construct the product proximity matrix,
extract the Maximum Spanning Tree (MST) backbone, and compute country-product
density, distance, and opportunity gain metrics for industrial diversification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from src.matrix_builder import BipartiteNetwork


@dataclass(frozen=True)
class NetworkTopologyResults:
    """Structured container for product space network topology outputs."""

    proximity: np.ndarray
    mst: np.ndarray
    density: np.ndarray
    distance: np.ndarray
    countries: list[str]
    products: list[Any]
    year: int | None = None
    opportunity_gain: np.ndarray | None = None

    @property
    def proximity_df(self) -> pd.DataFrame:
        """Product proximity matrix as a DataFrame indexed by product codes."""
        return pd.DataFrame(self.proximity, index=self.products, columns=self.products)

    @property
    def mst_df(self) -> pd.DataFrame:
        """MST adjacency matrix as a DataFrame indexed by product codes."""
        return pd.DataFrame(self.mst, index=self.products, columns=self.products)

    @property
    def mst_edges_df(self) -> pd.DataFrame:
        """Tidy DataFrame containing all undirected edges of the MST."""
        return extract_mst_edges(self.mst, self.products)

    @property
    def num_connected_components(self) -> int:
        """Count of connected components in the product proximity graph."""
        return count_connected_components(self.proximity)

    @property
    def density_df(self) -> pd.DataFrame:
        """Country-product density matrix as a DataFrame (countries x products)."""
        return pd.DataFrame(self.density, index=self.countries, columns=self.products)

    @property
    def distance_df(self) -> pd.DataFrame:
        """Country-product distance matrix as a DataFrame (countries x products)."""
        return pd.DataFrame(self.distance, index=self.countries, columns=self.products)

    @property
    def opportunity_gain_df(self) -> pd.DataFrame | None:
        """Country-product opportunity gain matrix as a DataFrame, or None if not computed."""
        if self.opportunity_gain is None:
            return None
        return pd.DataFrame(self.opportunity_gain, index=self.countries, columns=self.products)

    def get_unexploited_opportunities(
        self,
        country: str,
        M: np.ndarray | BipartiteNetwork,
        pci: np.ndarray | pd.Series | None = None,
        top_n: int | None = None,
    ) -> pd.DataFrame:
        """Filter unexploited products (M_cp == 0) for a given country and rank opportunities.

        Args:
            country: Country ISO code.
            M: Binary adjacency matrix or BipartiteNetwork container.
            pci: Optional Product Complexity Index array or Series.
            top_n: If specified, limit output to top N candidates.

        Returns:
            DataFrame of unexploited products with distance, density, and optional PCI / gain.

        Raises:
            ValueError: If country is not found in the results.
        """
        if country not in self.countries:
            raise ValueError(f"Country '{country}' not found in network results.")

        c_idx = self.countries.index(country)
        M_mat = M.M if isinstance(M, BipartiteNetwork) else M

        unexploited_mask = M_mat[c_idx] == 0
        unexp_products = [p for p, is_unexp in zip(self.products, unexploited_mask) if is_unexp]
        unexp_indices = np.where(unexploited_mask)[0]

        data: dict[str, Any] = {
            "product": unexp_products,
            "distance": self.distance[c_idx, unexp_indices],
            "density": self.density[c_idx, unexp_indices],
        }

        if pci is not None:
            pci_arr = pci.to_numpy() if isinstance(pci, pd.Series) else np.asarray(pci)
            data["pci"] = pci_arr[unexp_indices]

        if self.opportunity_gain is not None:
            data["opportunity_gain"] = self.opportunity_gain[c_idx, unexp_indices]

        res_df = pd.DataFrame(data).sort_values("distance", ascending=True).reset_index(drop=True)
        if top_n is not None:
            res_df = res_df.head(top_n)
        return res_df


def compute_proximity(
    M: np.ndarray,
    ubiquity: np.ndarray | None = None,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Compute symmetric product proximity matrix phi using minimum conditional probabilities.

    The proximity between products p and p' is defined as:
        phi_{pp'} = min( P(RCA_p >= 1 | RCA_{p'} >= 1), P(RCA_{p'} >= 1 | RCA_p >= 1) )
                  = (M^T M)_{pp'} / max(k_{p,0}, k_{p',0})

    For products with positive ubiquity (k_{p,0} > 0), self-proximity is 1.0 (phi_{pp} = 1.0).
    For products with zero ubiquity (k_{p,0} == 0), proximity is 0.0 for all pairs
    including the diagonal (phi_{pp} = 0.0), reflecting the absence of capability evidence.

    Args:
        M: Binary adjacency matrix of shape (C, P) where M_{cp} = I(RCA_{cp} >= 1).
        ubiquity: Optional precomputed product ubiquity vector of shape (P,).
        dtype: Numerical data type for calculation and storage (default: np.float64; np.float32 supported).

    Returns:
        Symmetric proximity matrix phi of shape (P, P) with values in [0, 1].

    Raises:
        ValueError: If M is not a 2D array.
    """
    if M.ndim != 2:
        raise ValueError(f"M must be a 2D array, got shape {M.shape}.")

    P = M.shape[1]
    if P == 0:
        return np.empty((0, 0), dtype=dtype)

    if ubiquity is None:
        ubiquity = M.sum(axis=0)

    # Product co-export counts: C_{pp'} = sum_c M_{cp} M_{cp'}
    C = np.dot(M.T.astype(dtype), M.astype(dtype))

    # Pairwise maximum ubiquity denominator: max(k_p, k_{p'})
    denom = np.maximum(ubiquity[:, None], ubiquity[None, :]).astype(dtype)

    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(denom > 0, C / denom, 0.0).astype(dtype)

    # Enforce exact symmetry and boundary constraints
    phi = 0.5 * (phi + phi.T)
    phi = np.clip(phi, 0.0, 1.0)
    np.fill_diagonal(phi, 1.0)

    # Zero ubiquity products have no observed exports; set their diagonal to 0.0
    zero_ubiq = ubiquity == 0
    if np.any(zero_ubiq):
        phi[zero_ubiq, zero_ubiq] = 0.0

    return phi.astype(dtype)


def count_connected_components(proximity: np.ndarray, threshold: float = 0.0) -> int:
    """Compute the number of connected components in the product proximity graph.

    Args:
        proximity: Symmetric proximity matrix of shape (P, P).
        threshold: Edge weight cutoff below which an edge is considered absent (default 0.0).

    Returns:
        Number of connected components K (K = 1 indicates a fully connected graph).
    """
    P = proximity.shape[0]
    if P <= 1:
        return P

    phi_no_diag = proximity.copy()
    np.fill_diagonal(phi_no_diag, 0.0)

    adj = (phi_no_diag > threshold).astype(np.int32)
    n_components, _ = connected_components(csr_matrix(adj), directed=False)
    return int(n_components)


def compute_mst(proximity: np.ndarray) -> np.ndarray:
    """Extract the Maximum Spanning Tree (or Spanning Forest) from a product proximity matrix.

    Finds the tree (or spanning forest if the graph is disconnected) that maximizes the total
    proximity edge weight, using SciPy's Kruskal solver on negated proximity weights.
    For a graph with P products and K connected components, the resulting forest contains
    strictly P - K undirected edges.

    Args:
        proximity: Symmetric proximity matrix of shape (P, P).

    Returns:
        Symmetric adjacency matrix of shape (P, P) representing the MST (or MSF) backbone.

    Raises:
        ValueError: If proximity is not square or 2D.
    """
    if proximity.ndim != 2 or proximity.shape[0] != proximity.shape[1]:
        raise ValueError(f"Proximity matrix must be square 2D, got shape {proximity.shape}.")

    P = proximity.shape[0]
    if P <= 1:
        return np.zeros((P, P), dtype=proximity.dtype)

    # Zero out diagonal to avoid self-loops in tree extraction
    phi_no_diag = proximity.copy()
    np.fill_diagonal(phi_no_diag, 0.0)

    # SciPy solves minimum spanning tree on sparse graphs.
    # Negating proximity weights turns the problem into a maximum spanning tree.
    mst_sparse = minimum_spanning_tree(csr_matrix(-phi_no_diag))
    mst_dense = -mst_sparse.toarray()

    # Symmetrize tree adjacency matrix
    mst_sym = np.maximum(mst_dense, mst_dense.T)
    return mst_sym.astype(proximity.dtype)


def extract_mst_edges(mst: np.ndarray, products: Sequence[Any]) -> pd.DataFrame:
    """Extract a tidy edge list from a symmetric MST adjacency matrix.

    Args:
        mst: Symmetric MST adjacency matrix of shape (P, P).
        products: Sequence of product identifiers of length P.

    Returns:
        DataFrame with columns ['product_u', 'product_v', 'proximity'] sorted descending by proximity.

    Raises:
        ValueError: If dimensions of mst and products do not match.
    """
    P = mst.shape[0]
    if len(products) != P:
        raise ValueError(f"Length of products ({len(products)}) does not match mst size ({P}).")

    rows, cols = np.triu_indices(P, k=1)
    weights = mst[rows, cols]
    nonzero_mask = weights > 0

    edge_u = [products[r] for r in rows[nonzero_mask]]
    edge_v = [products[c] for c in cols[nonzero_mask]]
    edge_w = weights[nonzero_mask]

    df = pd.DataFrame({
        "product_u": edge_u,
        "product_v": edge_v,
        "proximity": edge_w,
    })
    return df.sort_values("proximity", ascending=False).reset_index(drop=True)


def compute_product_space_backbone(
    proximity: np.ndarray,
    threshold: float = 0.55,
) -> np.ndarray:
    """Build the product space backbone by combining the MST with high-proximity edges.

    Following Hidalgo et al. (2007) and Hausmann & Klinger (2007), the Product Space
    network consists of all edges in the Maximum Spanning Tree plus all pairwise edges
    with proximity >= threshold. This ensures graph connectivity while preserving
    dense clusters of related products.

    Args:
        proximity: Symmetric proximity matrix of shape (P, P).
        threshold: Proximity cutoff for additional edges (default 0.55).

    Returns:
        Symmetric adjacency matrix of shape (P, P) representing the combined Product Space graph.
    """
    mst = compute_mst(proximity)
    phi_no_diag = proximity.copy()
    np.fill_diagonal(phi_no_diag, 0.0)

    # Edge weights: keep if in MST or if proximity >= threshold
    high_prox_mask = phi_no_diag >= threshold
    backbone = np.where((mst > 0) | high_prox_mask, phi_no_diag, 0.0)

    return backbone


def compute_density(
    M: np.ndarray,
    proximity: np.ndarray,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Compute country-product density matrix omega.

    The density of product p around country c's export basket measures how close
    country c is to product p based on products it already competitively exports (RCA >= 1):
        omega_{cp} = sum_{p' != p} M_{cp'} phi_{p'p} / sum_{p' != p} phi_{p'p}
                   = (M phi_off)_{cp} / sum_{p' != p} phi_{p'p}

    where phi_off is the proximity matrix with its diagonal removed (a product is not its
    own neighbour; including phi_pp = 1 would deflate every density).

    Args:
        M: Binary adjacency matrix of shape (C, P).
        proximity: Product proximity matrix of shape (P, P).
        dtype: Desired numerical data type for computation (default: np.float64; np.float32 supported).

    Returns:
        Density matrix omega of shape (C, P) with values in [0, 1].

    Raises:
        ValueError: If matrix dimensions are incompatible.
    """
    if M.ndim != 2 or proximity.ndim != 2:
        raise ValueError("M and proximity must both be 2D matrices.")
    if M.shape[1] != proximity.shape[0] or proximity.shape[0] != proximity.shape[1]:
        raise ValueError(
            f"Incompatible shapes: M has shape {M.shape}, proximity has shape {proximity.shape}."
        )

    # Off-diagonal proximity: a product is not its own neighbour
    phi_off = proximity.astype(dtype).copy()
    np.fill_diagonal(phi_off, 0.0)

    # Column sums of off-diagonal proximity: sum_{p' != p} phi_{p'p}
    phi_col_sums = phi_off.sum(axis=0)

    # Numerator: sum_{p' != p} M_{cp'} phi_{p'p} = (M @ phi_off)_{cp}
    numerator = np.dot(M.astype(dtype), phi_off)

    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(phi_col_sums > 0, numerator / phi_col_sums[None, :], 0.0).astype(dtype)

    return np.clip(density, 0.0, 1.0)


def compute_distance(
    M: np.ndarray,
    proximity: np.ndarray,
    density: np.ndarray | None = None,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Compute country-product capability distance matrix d_{cp} = 1 - omega_{cp}.

    Distance measures the capability gap between a country's current export basket
    and product p. Values range from 0 (all related capabilities present) to 1
    (no related capabilities present).

    Args:
        M: Binary adjacency matrix of shape (C, P).
        proximity: Product proximity matrix of shape (P, P).
        density: Optional precomputed density matrix of shape (C, P).
        dtype: Desired numerical data type (default: np.float64; np.float32 supported).

    Returns:
        Distance matrix d of shape (C, P) with values in [0, 1].
    """
    if density is None:
        density = compute_density(M, proximity, dtype=dtype)

    distance = (1.0 - density).astype(dtype)
    return np.clip(distance, 0.0, 1.0)


def compute_opportunity_gain(
    M: np.ndarray,
    proximity: np.ndarray,
    pci: np.ndarray | pd.Series,
    density: np.ndarray | None = None,
    dtype: np.dtype | type = np.float64,
    subtract_baseline: bool = False,
) -> np.ndarray:
    """Compute Opportunity Gain for each country-product pair.

    Opportunity Gain quantifies the complexity of the *other* products that would move closer
    to a country if it were to develop competitive advantage in product p. With the diagonal
    of the proximity matrix removed (phi_pp = 0, so a product never contributes to its own gain):

        gain_{cp} = sum_{p' != p} (phi_{pp'} / sum_{p'' != p'} phi_{p''p'}) * (1 - M_{cp'}) * PCI_{p'}

    Optionally (``subtract_baseline=True``) the country's current complexity-weighted
    closeness to p itself is removed:
        gain_{cp} -= omega_{cp} * PCI_p

    Args:
        M: Binary adjacency matrix of shape (C, P).
        proximity: Symmetric proximity matrix of shape (P, P).
        pci: Product Complexity Index vector of shape (P,).
        density: Optional precomputed density matrix of shape (C, P). Only used when
            ``subtract_baseline`` is True.
        dtype: Desired numerical data type (default: np.float64; np.float32 supported).
        subtract_baseline: If True, subtract ``omega_{cp} * PCI_p`` (legacy variant).

    Returns:
        Opportunity gain matrix of shape (C, P).

    Raises:
        ValueError: If PCI length does not match the product count.
    """
    pci_vec = pci.to_numpy(dtype=dtype) if isinstance(pci, pd.Series) else np.asarray(pci, dtype=dtype)
    if pci_vec.shape[0] != proximity.shape[0]:
        raise ValueError(
            f"PCI length ({pci_vec.shape[0]}) does not match product count ({proximity.shape[0]})."
        )

    # Off-diagonal proximity: a product is not its own neighbour
    phi_off = proximity.astype(dtype).copy()
    np.fill_diagonal(phi_off, 0.0)

    # Column sums of off-diagonal proximity: sum_{p'' != p'} phi_{p''p'}
    phi_col_sums = phi_off.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_phi = np.where(phi_col_sums > 0, phi_off / phi_col_sums[None, :], 0.0).astype(dtype)

    # Unexploited capability-weighted complexity: U_{cp'} = (1 - M_{cp'}) * PCI_{p'}
    U = (1.0 - M.astype(dtype)) * pci_vec[None, :]

    # sum_{p'} norm_phi_{pp'} * U_{cp'} = (U @ norm_phi.T)_{cp}
    opportunity_gain = np.dot(U, norm_phi.T).astype(dtype)

    if subtract_baseline:
        if density is None:
            density = compute_density(M, proximity, dtype=dtype)
        opportunity_gain = (opportunity_gain - density.astype(dtype) * pci_vec[None, :]).astype(dtype)

    return opportunity_gain


def analyze_network_topology(
    network: BipartiteNetwork,
    pci: np.ndarray | pd.Series | None = None,
    dtype: np.dtype | type = np.float64,
) -> NetworkTopologyResults:
    """Run full Product Space topological analysis on a BipartiteNetwork.

    Computes proximity matrix, MST backbone, density, distance, and optional
    opportunity gain for all countries and products.

    Args:
        network: BipartiteNetwork containing M, countries, products, and year.
        pci: Optional Product Complexity Index vector for opportunity gain computation.
        dtype: Desired floating point data type (default: np.float64; np.float32 supported).

    Returns:
        NetworkTopologyResults dataclass container with all computed metrics.
    """
    phi = compute_proximity(network.M, network.ubiquity, dtype=dtype)
    mst = compute_mst(phi)
    density = compute_density(network.M, phi, dtype=dtype)
    distance = compute_distance(network.M, phi, density=density, dtype=dtype)

    opp_gain: np.ndarray | None = None
    if pci is not None:
        opp_gain = compute_opportunity_gain(network.M, phi, pci=pci, density=density, dtype=dtype)

    return NetworkTopologyResults(
        proximity=phi,
        mst=mst,
        density=density,
        distance=distance,
        countries=network.countries,
        products=network.products,
        year=network.year,
        opportunity_gain=opp_gain,
    )
