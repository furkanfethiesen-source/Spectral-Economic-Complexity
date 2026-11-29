"""Bipartite matrix construction and RCA filtering for Economic Complexity.

This module provides tools to construct country-product export matrices from raw
trade data, calculate Balassa's Revealed Comparative Advantage (RCA) via fully
vectorized broadcasting, binarize the network with thresholding, and prune isolated
nodes to guarantee non-singular degree matrices for downstream spectral analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AnalysisParams:
    """Fixed parameters for economic complexity pipeline."""

    rca_threshold: float = 1.0
    start_year: int = 1995
    end_year: int = 2024
    raw_data_path: Path = PROJECT_ROOT / "data" / "raw" / "hs92_country_product_year_1.csv"
    raw_data_4digit_path: Path = PROJECT_ROOT / "data" / "raw" / "hs92_country_product_year_4.csv"
    official_rankings_path: Path = PROJECT_ROOT / "data" / "raw" / "growth_proj_eci_rankings.csv"
    processed_data_path: Path = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class BipartiteNetwork:
    """Structured container for bipartite trade matrix and metadata."""

    M: np.ndarray
    rca: np.ndarray
    X: np.ndarray
    countries: list[str]
    products: list[Any]
    year: int

    @property
    def diversity(self) -> np.ndarray:
        """Compute country diversity vector k_{c,0} = sum_p M_{cp} (row sums of M)."""
        return self.M.sum(axis=1)

    @property
    def ubiquity(self) -> np.ndarray:
        """Compute product ubiquity vector k_{p,0} = sum_c M_{cp} (column sums of M)."""
        return self.M.sum(axis=0)


def pivot_trade_data(
    df: pd.DataFrame,
    target_year: int,
    country_col: str = "country_iso3_code",
    product_col: str = "product_hs92_code",
    value_col: str = "export_value",
) -> tuple[np.ndarray, list[str], list[Any]]:
    """Filter trade data for a target year and pivot into a 2D export matrix.

    Args:
        df: Input DataFrame containing international trade records.
        target_year: The year to extract.
        country_col: Column name identifying countries.
        product_col: Column name identifying products.
        value_col: Column name representing trade values.

    Returns:
        A tuple of (X, countries, products) where:
            - X: 2D NumPy array of shape (C, P) with dtype np.float64.
            - countries: List of country labels corresponding to rows.
            - products: List of product labels corresponding to columns.

    Raises:
        ValueError: If target_year is not found in the dataset.
    """
    df_year = df[df["year"] == target_year].copy()
    if df_year.empty:
        raise ValueError(f"No records found for target_year={target_year}.")

    df_year[value_col] = df_year[value_col].astype(np.float64)

    pivot_df = df_year.pivot_table(
        index=country_col,
        columns=product_col,
        values=value_col,
        aggfunc="sum",
        fill_value=0.0,
    )

    X: np.ndarray = pivot_df.to_numpy(dtype=np.float64)
    countries: list[str] = [str(c) for c in pivot_df.index]
    products: list[Any] = list(pivot_df.columns)

    return X, countries, products


def compute_rca(X: np.ndarray) -> np.ndarray:
    """Compute Balassa's Revealed Comparative Advantage (RCA) matrix.

    Vectorized computation without loops using NumPy broadcasting and keepdims:
        RCA_cp = (X_cp / sum_p' X_cp') / (sum_c' X_c'p / sum_c',p' X_c'p')

    Division by zero is guarded via np.divide(..., out=..., where=...) to prevent
    RuntimeWarnings and NaN/Inf singularities when handling zero-export entities.

    Args:
        X: 2D export matrix of shape (C, P).

    Returns:
        RCA matrix of shape (C, P) with dtype np.float64.
    """
    # Country totals (row sums): shape (C, 1)
    country_totals = X.sum(axis=1, keepdims=True)

    # Product totals (column sums): shape (1, P)
    product_totals = X.sum(axis=0, keepdims=True)

    # World total trade: scalar
    world_total = float(X.sum())

    # Share of product p in country c's export basket: shape (C, P)
    numerator = np.divide(
        X,
        country_totals,
        out=np.zeros_like(X, dtype=np.float64),
        where=(country_totals > 0),
    )

    # Share of product p in global trade: shape (1, P)
    denominator = np.divide(
        product_totals,
        world_total,
        out=np.zeros_like(product_totals, dtype=np.float64),
        where=(world_total > 0),
    )

    # RCA_cp: shape (C, P)
    rca = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(X, dtype=np.float64),
        where=(denominator > 0),
    )

    return rca


def threshold_rca(rca: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Binarize continuous RCA matrix into binary adjacency matrix M.

    M_cp = 1.0 if RCA_cp >= threshold else 0.0.

    Args:
        rca: Continuous RCA matrix.
        threshold: Cut-off threshold (default 1.0).

    Returns:
        Binarized adjacency matrix M with dtype np.float64.
    """
    return (rca >= threshold).astype(np.float64)


def prune_isolated_nodes(
    M: np.ndarray,
    countries: Sequence[str],
    products: Sequence[Any],
    X: np.ndarray | None = None,
    rca: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], list[Any], np.ndarray | None, np.ndarray | None]:
    """Iteratively prune zero-degree countries and products (Singularity Guard).

    Pruning an isolated country (diversity = 0) can cause ubiquity of certain
    products to drop to 0, and vice versa. An iterative loop ensures that the
    resulting matrix has strictly positive row and column sums, preventing
    singularities when inverting degree matrices in spectral analysis.

    Args:
        M: Binary adjacency matrix of shape (C, P).
        countries: Country labels of length C.
        products: Product labels of length P.
        X: Optional raw export matrix to slice synchronously.
        rca: Optional continuous RCA matrix to slice synchronously.

    Returns:
        Tuple of (pruned_M, pruned_countries, pruned_products, pruned_X, pruned_rca).

    Raises:
        ValueError: If all nodes are pruned (empty network).
    """
    curr_M = M.copy()
    curr_countries = np.array(countries, dtype=object)
    curr_products = np.array(products, dtype=object)
    curr_X = X.copy() if X is not None else None
    curr_rca = rca.copy() if rca is not None else None

    while True:
        diversity = curr_M.sum(axis=1)
        ubiquity = curr_M.sum(axis=0)

        valid_countries = diversity > 0
        valid_products = ubiquity > 0

        # Terminate when all remaining nodes have positive degrees
        if np.all(valid_countries) and np.all(valid_products):
            break

        if not np.any(valid_countries) or not np.any(valid_products):
            raise ValueError("All countries or products were pruned. The network is empty.")

        # Slice 2D matrices using cross-indexing
        curr_M = curr_M[np.ix_(valid_countries, valid_products)]
        curr_countries = curr_countries[valid_countries]
        curr_products = curr_products[valid_products]

        if curr_X is not None:
            curr_X = curr_X[np.ix_(valid_countries, valid_products)]
        if curr_rca is not None:
            curr_rca = curr_rca[np.ix_(valid_countries, valid_products)]

    return (
        curr_M,
        list(curr_countries),
        list(curr_products),
        curr_X,
        curr_rca,
    )


def build_bipartite_network(
    df: pd.DataFrame,
    target_year: int,
    threshold: float = 1.0,
    prune: bool = True,
) -> BipartiteNetwork:
    """Build, threshold, and optionally prune a bipartite country-product trade network.

    Args:
        df: Input trade DataFrame.
        target_year: Year to analyze.
        threshold: RCA threshold for binarization (default 1.0).
        prune: Whether to iteratively remove zero-degree isolated nodes.

    Returns:
        BipartiteNetwork instance with M, rca, X, labels, and year.
    """
    X, countries, products = pivot_trade_data(df, target_year)
    rca = compute_rca(X)
    M = threshold_rca(rca, threshold=threshold)

    if prune:
        M, countries, products, X, rca = prune_isolated_nodes(
            M=M,
            countries=countries,
            products=products,
            X=X,
            rca=rca,
        )
        assert X is not None and rca is not None

    return BipartiteNetwork(
        M=M,
        rca=rca,
        X=X,
        countries=countries,
        products=products,
        year=target_year,
    )
