"""Kullback-Leibler (KL) Divergence and Information-Theoretic Analysis module.

This module provides tools for:
- Discrete probability normalization and epsilon-Laplace smoothing.
- Relative entropy (KL Divergence), symmetric Jensen-Shannon Divergence (JSD), and metric distance.
- Export portfolio specialization divergence against the global benchmark (Balassa RCA expectation).
- Temporal structural velocity measuring industrial transformation rate.
- Pairwise country-country portfolio divergence matrices.
- Graph spectral density divergence.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


def normalize_probability_distribution(
    X: np.ndarray,
    axis: int = -1,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Transform a non-negative array into valid probability distributions with optional smoothing.

    P_tilde = (X + epsilon) / sum(X + epsilon, axis=axis)

    Args:
        X: Non-negative array of counts, trade volumes, or weights.
        axis: Axis along which the distribution sums to 1.
        epsilon: Non-negative smoothing constant (default 1e-12). If 0, normalizes X directly.

    Returns:
        Probability distribution array where sum(P, axis=axis) == 1.0.

    Raises:
        ValueError: If X contains negative values or epsilon is negative.
    """
    if epsilon < 0:
        raise ValueError(f"Epsilon cannot be negative, got {epsilon}")
    if np.any(X < 0):
        raise ValueError("Input array X cannot contain negative values.")

    if epsilon > 0:
        X_smoothed = X.astype(np.float64) + epsilon
    else:
        X_smoothed = X.astype(np.float64)

    sums = np.sum(X_smoothed, axis=axis, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Cannot normalize zero-sum array without positive epsilon.")

    return X_smoothed / sums


def kullback_leibler_divergence(
    P: np.ndarray,
    Q: np.ndarray,
    axis: int = -1,
    base: float = 2.0,
    epsilon: float = 1e-12,
    assume_normalized: bool = False,
) -> np.ndarray:
    """Compute Kullback-Leibler divergence D_KL(P || Q) = sum P(x) * log(P(x) / Q(x)).

    Args:
        P: True/reference probability distribution.
        Q: Approximating/comparison probability distribution.
        axis: Axis along which probabilities sum to 1.
        base: Logarithm base (default 2.0 for bits, e for nats).
        epsilon: Smoothing constant if P and Q are not already strictly positive.
        assume_normalized: If True, P and Q are used as-is (already normalized, and smoothed
            if needed). No additional epsilon smoothing or renormalization is applied, so
            smoothing is applied exactly once along a computation chain.

    Returns:
        Array of KL divergence values.

    Raises:
        ValueError: If shapes mismatch or base <= 0 or base == 1.
    """
    if P.shape != Q.shape:
        raise ValueError(f"Shape mismatch between P {P.shape} and Q {Q.shape}")
    if base <= 0 or base == 1.0:
        raise ValueError(f"Logarithm base must be positive and != 1, got {base}")

    if assume_normalized:
        P_norm = np.asarray(P, dtype=np.float64)
        Q_norm = np.asarray(Q, dtype=np.float64)
    else:
        # Ensure strictly positive and normalized distributions
        P_norm = normalize_probability_distribution(P, axis=axis, epsilon=epsilon)
        Q_norm = normalize_probability_distribution(Q, axis=axis, epsilon=epsilon)

    # Robust evaluation: 0 * log(0 / q) = 0 by continuity
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((P_norm > 0) & (Q_norm > 0), P_norm / Q_norm, 1.0)
        log_ratio = np.log(ratio) / np.log(base)
        term = np.where(P_norm > 0, P_norm * log_ratio, 0.0)
        kl = np.sum(term, axis=axis)

    # Numerical precision guard: D_KL is mathematically non-negative
    return np.maximum(kl, 0.0)


def jensen_shannon_divergence(
    P: np.ndarray,
    Q: np.ndarray,
    axis: int = -1,
    base: float = 2.0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute symmetric Jensen-Shannon Divergence: JSD(P || Q) = 0.5 * D_KL(P || M) + 0.5 * D_KL(Q || M).

    where M = 0.5 * (P + Q).

    Args:
        P: Probability distribution array.
        Q: Probability distribution array.
        axis: Axis along which distributions sum to 1.
        base: Logarithm base (default 2.0, which bounds JSD in [0, 1]).
        epsilon: Smoothing constant.

    Returns:
        Array of JSD values.
    """
    if P.shape != Q.shape:
        raise ValueError(f"Shape mismatch between P {P.shape} and Q {Q.shape}")

    P_norm = normalize_probability_distribution(P, axis=axis, epsilon=epsilon)
    Q_norm = normalize_probability_distribution(Q, axis=axis, epsilon=epsilon)

    M = 0.5 * (P_norm + Q_norm)

    kl_p_m = kullback_leibler_divergence(P_norm, M, axis=axis, base=base, assume_normalized=True)
    kl_q_m = kullback_leibler_divergence(Q_norm, M, axis=axis, base=base, assume_normalized=True)

    jsd = 0.5 * (kl_p_m + kl_q_m)
    return np.maximum(jsd, 0.0)


def jensen_shannon_distance(
    P: np.ndarray,
    Q: np.ndarray,
    axis: int = -1,
    base: float = 2.0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute Jensen-Shannon Distance sqrt(JSD(P || Q)), a true mathematical metric.

    Satisfies symmetry, non-negativity, identity of indiscernibles, and the triangle inequality.

    Args:
        P: Probability distribution array.
        Q: Probability distribution array.
        axis: Axis along which distributions sum to 1.
        base: Logarithm base (default 2.0).
        epsilon: Smoothing constant.

    Returns:
        Array of JS distances.
    """
    jsd = jensen_shannon_divergence(P, Q, axis=axis, base=base, epsilon=epsilon)
    return np.sqrt(jsd)


def jeffreys_divergence(
    P: np.ndarray,
    Q: np.ndarray,
    axis: int = -1,
    base: float = 2.0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute symmetric Jeffreys divergence D_sym(P, Q) = D_KL(P || Q) + D_KL(Q || P).

    Args:
        P: Probability distribution array.
        Q: Probability distribution array.
        axis: Axis along which distributions sum to 1.
        base: Logarithm base (default 2.0).
        epsilon: Smoothing constant.

    Returns:
        Array of symmetric Jeffreys divergence values.
    """
    P_norm = normalize_probability_distribution(P, axis=axis, epsilon=epsilon)
    Q_norm = normalize_probability_distribution(Q, axis=axis, epsilon=epsilon)
    kl_pq = kullback_leibler_divergence(P_norm, Q_norm, axis=axis, base=base, assume_normalized=True)
    kl_qp = kullback_leibler_divergence(Q_norm, P_norm, axis=axis, base=base, assume_normalized=True)
    return kl_pq + kl_qp


def compute_specialization_divergence(
    export_matrix: np.ndarray,
    epsilon: float = 1e-12,
    base: float = 2.0,
) -> np.ndarray:
    """Compute country-level specialization divergence D_KL(P_c || Q_world) against the global market.

    Mathematical identity with Balassa RCA:
    D_KL(P_c || Q_world) = sum_p s_cp * log(RCA_cp)

    Quantifies how far country c's export portfolio deviates from global technological neutrality.

    Args:
        export_matrix: Country-product trade flow matrix of shape (C, P).
        epsilon: Smoothing constant.
        base: Logarithm base (default 2.0).

    Returns:
        1D array of shape (C,) containing the specialization divergence for each country.

    Raises:
        ValueError: If export_matrix is not 2D.
    """
    if export_matrix.ndim != 2:
        raise ValueError(f"export_matrix must be 2D of shape (C, P), got shape {export_matrix.shape}")

    # Country export distributions P_c(p)
    P = normalize_probability_distribution(export_matrix, axis=1, epsilon=epsilon)

    # World export distribution Q_world(p) = sum_c X_cp / sum_cp X_cp
    world_raw = np.sum(export_matrix, axis=0, keepdims=True)
    Q = normalize_probability_distribution(world_raw, axis=1, epsilon=epsilon)

    # Broadcast Q across all countries
    Q_broadcast = np.repeat(Q, P.shape[0], axis=0)

    return kullback_leibler_divergence(P, Q_broadcast, axis=1, base=base, assume_normalized=True)


def compute_temporal_structural_velocity(
    export_t1: np.ndarray,
    export_t2: np.ndarray,
    metric: Literal["jsd", "jsd_distance", "kl"] = "jsd",
    epsilon: float = 1e-12,
    base: float = 2.0,
) -> np.ndarray:
    """Compute the velocity of industrial transformation for each country between two time periods.

    Measures the information-theoretic distance between country c's export basket at t1 and t2:
    velocity_c = Divergence(P_c^(t2) || P_c^(t1)).

    Args:
        export_t1: Trade matrix at time t1 of shape (C, P).
        export_t2: Trade matrix at time t2 of shape (C, P).
        metric: Divergence metric to use ('jsd', 'jsd_distance', or 'kl').
        epsilon: Smoothing constant.
        base: Logarithm base (default 2.0).

    Returns:
        1D array of shape (C,) representing the structural velocity for each country.

    Raises:
        ValueError: If matrix shapes mismatch or metric is unrecognized.
    """
    if export_t1.shape != export_t2.shape:
        raise ValueError(f"Shape mismatch: export_t1 is {export_t1.shape}, export_t2 is {export_t2.shape}")

    P1 = normalize_probability_distribution(export_t1, axis=1, epsilon=epsilon)
    P2 = normalize_probability_distribution(export_t2, axis=1, epsilon=epsilon)

    if metric == "jsd":
        return jensen_shannon_divergence(P2, P1, axis=1, base=base, epsilon=0.0)
    if metric == "jsd_distance":
        return jensen_shannon_distance(P2, P1, axis=1, base=base, epsilon=0.0)
    if metric == "kl":
        return kullback_leibler_divergence(P2, P1, axis=1, base=base, epsilon=0.0)

    raise ValueError(f"Unrecognized metric '{metric}'. Expected 'jsd', 'jsd_distance', or 'kl'.")


def compute_pairwise_portfolio_divergence(
    export_matrix: np.ndarray,
    metric: Literal["jsd_distance", "jsd", "jeffreys"] = "jsd_distance",
    epsilon: float = 1e-12,
    base: float = 2.0,
) -> np.ndarray:
    """Compute symmetric pairwise portfolio divergence matrix between all countries.

    Args:
        export_matrix: Trade matrix of shape (C, P).
        metric: Metric to compute ('jsd_distance', 'jsd', or 'jeffreys').
        epsilon: Smoothing constant.
        base: Logarithm base.

    Returns:
        Symmetric matrix of shape (C, C) containing pairwise divergence values.

    Raises:
        ValueError: If export_matrix is not 2D.
    """
    if export_matrix.ndim != 2:
        raise ValueError(f"export_matrix must be 2D, got shape {export_matrix.shape}")

    C = export_matrix.shape[0]
    P = normalize_probability_distribution(export_matrix, axis=1, epsilon=epsilon)

    D = np.zeros((C, C), dtype=np.float64)
    if C < 2:
        return D

    i_indices, j_indices = np.triu_indices(C, k=1)
    P_i = P[i_indices]
    P_j = P[j_indices]

    if metric == "jsd_distance":
        dists = jensen_shannon_distance(P_i, P_j, axis=1, base=base, epsilon=0.0)
    elif metric == "jsd":
        dists = jensen_shannon_divergence(P_i, P_j, axis=1, base=base, epsilon=0.0)
    elif metric == "jeffreys":
        dists = jeffreys_divergence(P_i, P_j, axis=1, base=base, epsilon=0.0)
    else:
        raise ValueError(f"Unrecognized metric: '{metric}'")

    D[i_indices, j_indices] = dists
    D[j_indices, i_indices] = dists
    return D


def spectral_density(
    eigenvalues: np.ndarray,
    grid: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    """Gaussian kernel density estimate of an eigenvalue spectrum on a fixed grid.

    rho(x) = (1/n) * sum_i N(x; lambda_i, bandwidth^2), renormalized to sum to 1 on the grid
    so that it is a discrete probability distribution over grid cells. Because every
    eigenvalue contributes with weight 1/n, the density is independent of the spectrum length.

    Args:
        eigenvalues: 1D array of eigenvalues.
        grid: 1D grid of evaluation points.
        bandwidth: Gaussian kernel standard deviation (> 0).

    Returns:
        1D array of shape ``grid.shape`` summing to 1.
    """
    z = (grid[:, None] - eigenvalues[None, :]) / bandwidth
    dens = np.exp(-0.5 * z * z).mean(axis=1)
    total = float(dens.sum())
    if total <= 0:
        raise ValueError("Spectral density underflowed to zero; increase bandwidth or widen range.")
    return dens / total  # type: ignore[no-any-return]


def compute_spectral_density_divergence(
    eigenvalues_1: np.ndarray,
    eigenvalues_2: np.ndarray,
    metric: Literal["jsd", "kl"] = "jsd",
    epsilon: float = 1e-12,
    base: float = 2.0,
    drop_trivial: Literal["none", "smallest", "largest"] = "none",
    n_grid: int = 512,
    bandwidth: float | None = None,
    value_range: tuple[float, float] | None = None,
) -> float:
    """Compute the divergence between the spectral densities of two networks.

    Each spectrum is mapped to a probability density over the *eigenvalue axis* with a Gaussian
    kernel density estimate evaluated on a common grid, and the divergence between the two
    densities is returned. Networks with different numbers of nodes (e.g. different country
    sets in different years) are therefore directly comparable, and the result does not depend
    on eigenvalue ordering/rank.

    Args:
        eigenvalues_1: Eigenvalue spectrum of network 1 (any length >= 1).
        eigenvalues_2: Eigenvalue spectrum of network 2 (any length >= 1).
        metric: 'jsd' or 'kl' (KL is D_KL(rho_1 || rho_2)).
        epsilon: Smoothing constant applied once to the grid densities.
        base: Logarithm base.
        drop_trivial: Remove the trivial eigenvalue before comparison: ``"smallest"`` for graph
            Laplacians (lambda_1 = 0), ``"largest"`` for similarity/transition operators
            (lambda_1 = 1), ``"none"`` to keep the full spectrum.
        n_grid: Number of grid points (default 512).
        bandwidth: Kernel standard deviation. Defaults to 5% of the combined spectral range.
        value_range: Optional (low, high) of the evaluation grid. Defaults to the combined
            eigenvalue range padded by three bandwidths.

    Returns:
        Scalar spectral divergence value.

    Raises:
        ValueError: If a spectrum is empty after trivial-eigenvalue removal, the metric is
            unrecognized, or ``bandwidth`` is not positive.
    """
    spectra: list[np.ndarray] = []
    for ev in (eigenvalues_1, eigenvalues_2):
        arr = np.sort(np.asarray(ev, dtype=np.float64).ravel())
        if drop_trivial == "smallest":
            arr = arr[1:]
        elif drop_trivial == "largest":
            arr = arr[:-1]
        elif drop_trivial != "none":
            raise ValueError(f"Unrecognized drop_trivial '{drop_trivial}'.")
        if arr.size == 0:
            raise ValueError("Spectrum is empty after removing the trivial eigenvalue.")
        spectra.append(arr)

    if metric not in ("jsd", "kl"):
        raise ValueError(f"Unrecognized metric '{metric}'. Expected 'jsd' or 'kl'.")

    lo = min(float(spectra[0].min()), float(spectra[1].min()))
    hi = max(float(spectra[0].max()), float(spectra[1].max()))
    span = hi - lo
    h = bandwidth if bandwidth is not None else (0.05 * span if span > 0 else 1e-3)
    if h <= 0:
        raise ValueError(f"bandwidth must be positive, got {h}")

    if value_range is None:
        value_range = (lo - 3.0 * h, hi + 3.0 * h)
    grid = np.linspace(value_range[0], value_range[1], n_grid)

    rho1 = normalize_probability_distribution(
        spectral_density(spectra[0], grid, h)[None, :], axis=1, epsilon=epsilon
    )
    rho2 = normalize_probability_distribution(
        spectral_density(spectra[1], grid, h)[None, :], axis=1, epsilon=epsilon
    )

    if metric == "jsd":
        return float(jensen_shannon_divergence(rho1, rho2, axis=1, base=base, epsilon=0.0)[0])
    return float(
        kullback_leibler_divergence(rho1, rho2, axis=1, base=base, assume_normalized=True)[0]
    )
