"""Ground-truth validation module for Economic Complexity.

This module benchmarks computed spectral ECI results against the official
Harvard Growth Lab Economic Complexity Index rankings (`growth_proj_eci_rankings.csv`).

It provides tools for:
- Loading and standardizing official Harvard Atlas rankings.
- Merging computed spectral results with official benchmarks on country ISO3 codes.
- Evaluating Pearson (r) and Spearman (rho) rank correlations and Mean Absolute Errors (MAE).
- Longitudinal validation across multi-year time-series.
- Quantifying structural information loss caused by product aggregation (1-digit vs. 4-digit).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.matrix_builder import (
    BipartiteNetwork,
    build_bipartite_network,
    compute_rca,
    pivot_trade_data,
    prune_isolated_nodes,
    threshold_rca,
)
from src.spectral_solver import SpectralResults, solve_spectral_complexity


@dataclass(frozen=True)
class ValidationMetrics:
    """Statistical validation metrics comparing computed ECI against ground truth."""

    year: int
    num_countries: int
    pearson_r: float
    pearson_pvalue: float
    spearman_rho: float
    spearman_pvalue: float
    mae_score: float
    mae_rank: float

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "year": self.year,
            "num_countries": self.num_countries,
            "pearson_r": self.pearson_r,
            "pearson_pvalue": self.pearson_pvalue,
            "spearman_rho": self.spearman_rho,
            "spearman_pvalue": self.spearman_pvalue,
            "mae_score": self.mae_score,
            "mae_rank": self.mae_rank,
        }


@dataclass(frozen=True)
class AggregationComparison:
    """Comparison of validation metrics across product aggregation levels (1-digit vs 4-digit)."""

    year: int
    metrics_1digit: ValidationMetrics
    metrics_4digit: ValidationMetrics
    delta_pearson_r: float
    delta_spearman_rho: float
    delta_mae_score: float
    delta_mae_rank: float

    def to_dict(self) -> dict[str, Any]:
        """Convert comparison to dictionary."""
        return {
            "year": self.year,
            "num_countries": self.metrics_4digit.num_countries,
            "pearson_r_1digit": self.metrics_1digit.pearson_r,
            "pearson_r_4digit": self.metrics_4digit.pearson_r,
            "delta_pearson_r": self.delta_pearson_r,
            "spearman_rho_1digit": self.metrics_1digit.spearman_rho,
            "spearman_rho_4digit": self.metrics_4digit.spearman_rho,
            "delta_spearman_rho": self.delta_spearman_rho,
            "mae_score_1digit": self.metrics_1digit.mae_score,
            "mae_score_4digit": self.metrics_4digit.mae_score,
            "delta_mae_score": self.delta_mae_score,
            "mae_rank_1digit": self.metrics_1digit.mae_rank,
            "mae_rank_4digit": self.metrics_4digit.mae_rank,
            "delta_mae_rank": self.delta_mae_rank,
        }


def load_official_rankings(
    path: Path | str,
    target_year: int | None = None,
    filter_in_rankings: bool = True,
) -> pd.DataFrame:
    """Load and parse official Harvard Growth Lab ECI rankings benchmark file.

    Args:
        path: Path to `growth_proj_eci_rankings.csv`.
        target_year: Optional year to filter by.
        filter_in_rankings: Whether to filter for countries where `in_rankings == True`.

    Returns:
        Cleaned pandas DataFrame containing official rankings data.

    Raises:
        FileNotFoundError: If the specified rankings file does not exist.
        ValueError: If required columns are missing from the benchmark file.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Official rankings file not found at: {path_obj}")

    df = pd.read_csv(path_obj)
    required_cols = {"country_iso3_code", "year", "eci_hs92", "eci_rank_hs92"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in rankings file: {missing}")

    # Standardize data types
    df["country_iso3_code"] = df["country_iso3_code"].astype(str).str.strip().str.upper()
    df["year"] = df["year"].astype(int)
    df["eci_hs92"] = pd.to_numeric(df["eci_hs92"], errors="coerce")
    df["eci_rank_hs92"] = pd.to_numeric(df["eci_rank_hs92"], errors="coerce")

    if filter_in_rankings and "in_rankings" in df.columns:
        df = df[df["in_rankings"] == True]  # noqa: E712

    if target_year is not None:
        df = df[df["year"] == target_year]

    return df.dropna(subset=["country_iso3_code", "eci_hs92", "eci_rank_hs92"]).copy()


def merge_eci_with_ground_truth(
    computed_eci: pd.Series | dict[str, float] | SpectralResults | pd.DataFrame,
    official_df: pd.DataFrame,
    target_year: int | None = None,
    computed_col_name: str = "eci_numpy",
    standardize_common: bool = True,
) -> pd.DataFrame:
    """Merge computed ECI scores with official ground truth benchmarks on country ISO codes.

    Standardizes both computed ECI and official benchmark ECI over the common overlapping
    country population (if standardize_common=True), and recomputes ordinal ranks within
    this common subset for both series (1 = highest ECI).

    Args:
        computed_eci: Computed ECI as SpectralResults, pd.Series, dict, or pd.DataFrame.
        official_df: DataFrame of official rankings loaded via `load_official_rankings`.
        target_year: Optional target year. Inferred from `SpectralResults.year` if provided.
        computed_col_name: Column name to use for computed ECI scores.
        standardize_common: Whether to standardize computed and official ECI scores to zero
            mean and unit variance over the common overlapping country subset, and recompute
            ordinal ranks within this common set (default: True).

    Returns:
        Merged DataFrame containing overlapping countries and both computed and official metrics.

    Raises:
        ValueError: If input format is invalid or target_year is missing.
    """
    # 1. Normalize computed_eci into a DataFrame with [country_iso3_code, eci_numpy]
    if isinstance(computed_eci, SpectralResults):
        if target_year is None:
            target_year = computed_eci.year
        comp_df = pd.DataFrame({
            "country_iso3_code": [str(c).strip().upper() for c in computed_eci.countries],
            computed_col_name: computed_eci.eci.astype(np.float64),
        })
    elif isinstance(computed_eci, pd.Series):
        comp_df = pd.DataFrame({
            "country_iso3_code": [str(c).strip().upper() for c in computed_eci.index],
            computed_col_name: pd.to_numeric(computed_eci.values, errors="coerce"),
        })
    elif isinstance(computed_eci, dict):
        comp_df = pd.DataFrame({
            "country_iso3_code": [str(c).strip().upper() for c in computed_eci.keys()],
            computed_col_name: [float(v) for v in computed_eci.values()],
        })
    elif isinstance(computed_eci, pd.DataFrame):
        comp_df = computed_eci.copy()
        if "country_iso3_code" not in comp_df.columns:
            raise ValueError("Input DataFrame must contain 'country_iso3_code' column.")
        if computed_col_name not in comp_df.columns:
            if "eci" in comp_df.columns:
                comp_df[computed_col_name] = comp_df["eci"]
            else:
                raise ValueError(
                    f"Input DataFrame must contain '{computed_col_name}' or 'eci' column."
                )
        comp_df["country_iso3_code"] = (
            comp_df["country_iso3_code"].astype(str).str.strip().str.upper()
        )
        comp_df = comp_df[["country_iso3_code", computed_col_name]].copy()
    else:
        raise ValueError(f"Unsupported computed_eci type: {type(computed_eci)}")

    comp_df = comp_df.dropna(subset=["country_iso3_code", computed_col_name])

    # 2. Filter official DataFrame for target year if specified
    off_df = official_df.copy()
    if target_year is not None and "year" in off_df.columns:
        off_df = off_df[off_df["year"] == target_year]
    if computed_col_name in off_df.columns:
        off_df = off_df.drop(columns=[computed_col_name])

    # 3. Inner merge on country_iso3_code
    merged = pd.merge(comp_df, off_df, on="country_iso3_code", how="inner")

    if merged.empty:
        return merged

    # 4. Standardize on common overlapping population if requested
    if standardize_common and len(merged) > 1:
        comp_vals = merged[computed_col_name].to_numpy(dtype=np.float64)
        comp_std = float(np.std(comp_vals))
        if comp_std > 0:
            merged[computed_col_name] = (comp_vals - np.mean(comp_vals)) / comp_std

        for off_col in ("eci_hs92", "eci_official", "official_eci"):
            if off_col in merged.columns:
                off_vals = pd.to_numeric(merged[off_col], errors="coerce").to_numpy(dtype=np.float64)
                off_std = float(np.nanstd(off_vals))
                if off_std > 0:
                    merged[off_col] = (off_vals - np.nanmean(off_vals)) / off_std

    # 5. Compute ordinal ranks on common subset (1 = highest ECI)
    if computed_col_name in ("eci_numpy", "eci"):
        rank_col_name = "eci_rank_numpy"
    else:
        rank_col_name = f"{computed_col_name}_rank"
    merged[rank_col_name] = (
        merged[computed_col_name]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    for off_rank_col, off_val_col in [("eci_rank_hs92", "eci_hs92"), ("eci_rank_official", "eci_official")]:
        if off_val_col in merged.columns and off_rank_col in merged.columns:
            # Preserve published rank and compute common-subset rank
            merged[f"{off_rank_col}_published"] = merged[off_rank_col]
            merged[f"{off_rank_col}_common"] = (
                merged[off_val_col]
                .rank(ascending=False, method="min")
                .astype(int)
            )
            merged[off_rank_col] = merged[f"{off_rank_col}_common"]

    # Sort descending by computed ECI
    merged = merged.sort_values(by=computed_col_name, ascending=False).reset_index(drop=True)

    return merged


def compute_validation_metrics(
    merged_df: pd.DataFrame,
    computed_col: str = "eci_numpy",
    official_col: str = "eci_hs92",
    rank_col_computed: str = "eci_rank_numpy",
    rank_col_official: str = "eci_rank_hs92",
    year: int | None = None,
    standardize_common: bool = True,
    rank_basis: str = "common",
) -> ValidationMetrics:
    """Compute Pearson and Spearman rank correlations and Mean Absolute Errors.

    If standardize_common=True, standardizes both computed and official score series
    (zero mean, unit variance) on the evaluated country set.

    Args:
        merged_df: DataFrame output from `merge_eci_with_ground_truth`.
        computed_col: Column name of computed continuous ECI.
        official_col: Column name of official benchmark ECI.
        rank_col_computed: Column name of computed ordinal rank.
        rank_col_official: Column name of official benchmark rank.
        year: Optional year label. Inferred from `merged_df['year']` if present.
        standardize_common: Whether to ensure standardization on common population.
        rank_basis: Choice of rank comparison basis ('common' or 'published').

    Returns:
        ValidationMetrics object.

    Raises:
        ValueError: If overlapping country count is less than 2.
    """
    n_countries = len(merged_df)
    if n_countries < 2:
        raise ValueError(
            f"Validation requires at least 2 overlapping countries, found {n_countries}."
        )

    eval_year = year
    if eval_year is None:
        if "year" in merged_df.columns and not merged_df["year"].empty:
            eval_year = int(merged_df["year"].iloc[0])
        else:
            eval_year = 0

    x_comp = merged_df[computed_col].to_numpy(dtype=np.float64)
    y_off = merged_df[official_col].to_numpy(dtype=np.float64)

    if standardize_common and n_countries > 1:
        x_std = float(np.std(x_comp))
        if x_std > 0:
            x_comp = (x_comp - np.mean(x_comp)) / x_std
        y_std = float(np.std(y_off))
        if y_std > 0:
            y_off = (y_off - np.mean(y_off)) / y_std

    # 1. Pearson Correlation
    pearson_res = stats.pearsonr(x_comp, y_off)
    r = float(pearson_res.statistic)
    p_r = float(pearson_res.pvalue)

    # 2. Spearman Rank Correlation
    spearman_res = stats.spearmanr(x_comp, y_off)
    rho = float(spearman_res.statistic)
    p_rho = float(spearman_res.pvalue)

    # 3. Score Mean Absolute Error (MAE)
    mae_score = float(np.mean(np.abs(x_comp - y_off)))

    # 4. Rank Mean Absolute Error (MAE)
    target_rank_col_official = rank_col_official
    if rank_basis == "published" and f"{rank_col_official}_published" in merged_df.columns:
        target_rank_col_official = f"{rank_col_official}_published"

    if rank_col_computed in merged_df.columns and target_rank_col_official in merged_df.columns:
        r_comp = merged_df[rank_col_computed].to_numpy(dtype=np.float64)
        r_off = merged_df[target_rank_col_official].to_numpy(dtype=np.float64)
        mae_rank = float(np.mean(np.abs(r_comp - r_off)))
    else:
        # Fallback: compute rank from scores
        r_comp = stats.rankdata(-x_comp, method="min")
        r_off = stats.rankdata(-y_off, method="min")
        mae_rank = float(np.mean(np.abs(r_comp - r_off)))

    return ValidationMetrics(
        year=eval_year,
        num_countries=n_countries,
        pearson_r=r,
        pearson_pvalue=p_r,
        spearman_rho=rho,
        spearman_pvalue=p_rho,
        mae_score=mae_score,
        mae_rank=mae_rank,
    )


def validate_year(
    trade_df: pd.DataFrame,
    official_df: pd.DataFrame,
    year: int,
    threshold: float = 1.0,
    prune: bool = True,
) -> tuple[ValidationMetrics, pd.DataFrame]:
    """Execute end-to-end spectral solving and ground-truth validation for a single year.

    Args:
        trade_df: Raw or filtered international trade DataFrame.
        official_df: Official Harvard rankings DataFrame.
        year: Target year to analyze.
        threshold: RCA threshold for bipartite network binarization (default 1.0).
        prune: Whether to iteratively prune isolated nodes.

    Returns:
        Tuple of (ValidationMetrics, merged_DataFrame).
    """
    df_year = trade_df[trade_df["year"] == year]
    if df_year.empty:
        raise ValueError(f"No trade records found for year {year} in trade_df.")

    # Build bipartite network and solve spectrum
    network = build_bipartite_network(df_year, target_year=year, threshold=threshold, prune=prune)
    results = solve_spectral_complexity(network)

    # Merge with ground truth and compute validation metrics
    merged = merge_eci_with_ground_truth(results, official_df, target_year=year)
    metrics = compute_validation_metrics(merged, year=year)

    return metrics, merged


def validate_across_years(
    trade_df: pd.DataFrame,
    official_df: pd.DataFrame,
    years: Sequence[int] | None = None,
    threshold: float = 1.0,
    prune: bool = True,
) -> pd.DataFrame:
    """Validate spectral ECI across multiple years and assemble a summary table.

    Args:
        trade_df: Trade DataFrame covering the requested years.
        official_df: Official Harvard rankings DataFrame.
        years: Sequence of years to evaluate. If None, evaluates all overlapping years.
        threshold: RCA cut-off threshold.
        prune: Whether to prune isolated nodes.

    Returns:
        DataFrame where each row contains validation metrics for one year.
    """
    trade_years = set(trade_df["year"].unique())
    official_years = set(official_df["year"].unique())
    common_years = sorted(trade_years.intersection(official_years))

    if years is not None:
        eval_years = [y for y in years if y in common_years]
    else:
        eval_years = common_years

    records: list[dict[str, Any]] = []
    for yr in eval_years:
        try:
            metrics, _ = validate_year(
                trade_df=trade_df,
                official_df=official_df,
                year=yr,
                threshold=threshold,
                prune=prune,
            )
            records.append(metrics.to_dict())
        except (ValueError, KeyError, FileNotFoundError, IndexError) as exc:
            warnings.warn(f"Failed validation for year {yr}: {exc}", UserWarning, stacklevel=2)
            records.append({
                "year": yr,
                "num_countries": 0,
                "pearson_r": np.nan,
                "pearson_pvalue": np.nan,
                "spearman_rho": np.nan,
                "spearman_pvalue": np.nan,
                "mae_score": np.nan,
                "mae_rank": np.nan,
                "error": str(exc),
            })

    return pd.DataFrame(records)


def quantify_aggregation_loss(
    metrics_1digit: ValidationMetrics,
    metrics_4digit: ValidationMetrics,
) -> AggregationComparison:
    """Quantify information loss caused by sector aggregation (1-digit vs 4-digit).

    Demonstrates how collapsing ~1,240 product categories into 10 broad macro-sectors
    degrades spectral resolution and rank accuracy against ground truth.

    Args:
        metrics_1digit: ValidationMetrics computed on 1-digit product data.
        metrics_4digit: ValidationMetrics computed on 4-digit product data.

    Returns:
        AggregationComparison containing delta values.

    Raises:
        ValueError: If comparison years do not match.
    """
    if metrics_1digit.year != metrics_4digit.year:
        raise ValueError(
            f"Cannot compare different years: 1-digit ({metrics_1digit.year}) vs "
            f"4-digit ({metrics_4digit.year})."
        )

    # Positive delta means 4-digit has higher correlation than 1-digit
    delta_r = metrics_4digit.pearson_r - metrics_1digit.pearson_r
    delta_rho = metrics_4digit.spearman_rho - metrics_1digit.spearman_rho

    # Positive delta_mae means 4-digit has lower error than 1-digit
    delta_mae_score = metrics_1digit.mae_score - metrics_4digit.mae_score
    delta_mae_rank = metrics_1digit.mae_rank - metrics_4digit.mae_rank

    return AggregationComparison(
        year=metrics_1digit.year,
        metrics_1digit=metrics_1digit,
        metrics_4digit=metrics_4digit,
        delta_pearson_r=delta_r,
        delta_spearman_rho=delta_rho,
        delta_mae_score=delta_mae_score,
        delta_mae_rank=delta_mae_rank,
    )


def generate_aggregation_comparison_report(
    trade_1digit_df: pd.DataFrame,
    trade_4digit_df: pd.DataFrame,
    official_df: pd.DataFrame,
    years: Sequence[int] | None = None,
    output_path: Path | str = Path("data/processed/aggregation_comparison_report.csv"),
    threshold: float = 1.0,
    prune: bool = True,
) -> pd.DataFrame:
    """Generate annual 1-digit vs 4-digit validation and information loss report and save to CSV.

    For each year, calculates:
    - year: The analysis year
    - num_countries: Overlapping countries evaluated
    - pearson_r_1digit: Pearson correlation for 1-digit
    - pearson_r_4digit: Pearson correlation for 4-digit
    - delta_pearson_r: Gain in Pearson correlation (4-digit - 1-digit)
    - spearman_rho_1digit: Spearman rank correlation for 1-digit
    - spearman_rho_4digit: Spearman rank correlation for 4-digit
    - delta_spearman_rho: Gain in Spearman rank correlation (4-digit - 1-digit)
    - mae_score_1digit: Continuous score MAE for 1-digit
    - mae_score_4digit: Continuous score MAE for 4-digit
    - delta_mae_score: Reduction in score MAE error (1-digit - 4-digit)
    - mae_rank_1digit: Ordinal rank MAE for 1-digit
    - mae_rank_4digit: Ordinal rank MAE for 4-digit
    - delta_mae_rank: Reduction in rank MAE error (1-digit - 4-digit)

    Args:
        trade_1digit_df: 1-digit product trade DataFrame.
        trade_4digit_df: 4-digit product trade DataFrame.
        official_df: Official Harvard rankings DataFrame.
        years: Sequence of years to evaluate. If None, evaluates all overlapping years.
        output_path: Target path to save CSV (default: data/processed/aggregation_comparison_report.csv).
        threshold: RCA threshold (default: 1.0).
        prune: Whether to iteratively prune isolated nodes (default: True).

    Returns:
        DataFrame containing the annual validation and comparison metrics.
    """
    common_years = sorted(
        set(trade_1digit_df["year"].unique())
        .intersection(set(trade_4digit_df["year"].unique()))
        .intersection(set(official_df["year"].unique()))
    )
    if years is not None:
        eval_years = [y for y in years if y in common_years]
    else:
        eval_years = common_years

    records: list[dict[str, Any]] = []
    for yr in eval_years:
        try:
            m1, _ = validate_year(
                trade_df=trade_1digit_df,
                official_df=official_df,
                year=yr,
                threshold=threshold,
                prune=prune,
            )
            m4, _ = validate_year(
                trade_df=trade_4digit_df,
                official_df=official_df,
                year=yr,
                threshold=threshold,
                prune=prune,
            )
            comp = quantify_aggregation_loss(m1, m4)
            records.append(comp.to_dict())
        except (ValueError, KeyError, FileNotFoundError, IndexError) as exc:
            warnings.warn(f"Failed aggregation comparison for year {yr}: {exc}", UserWarning, stacklevel=2)
            records.append({
                "year": yr,
                "num_countries": 0,
                "error": str(exc),
            })

    report_df = pd.DataFrame(records)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(out_p, index=False)

    return report_df


def generate_country_validation_panel(
    trade_1digit_df: pd.DataFrame,
    trade_4digit_df: pd.DataFrame,
    official_df: pd.DataFrame,
    years: Sequence[int] | None = None,
    output_path: Path | str = Path("data/processed/country_validation_panel.csv"),
    threshold: float = 1.0,
    prune: bool = True,
) -> pd.DataFrame:
    """Generate longitudinal country-level panel dataset comparing computed vs official ECI and ranks.

    Columns include:
    - year: The analysis year
    - country_iso3_code: ISO3 country code
    - eci_1digit, eci_rank_1digit: Computed 1-digit ECI and rank
    - eci_4digit, eci_rank_4digit: Computed 4-digit ECI and rank
    - eci_official, eci_rank_official: Ground-truth Harvard Atlas ECI and rank
    - abs_error_1digit: |eci_1digit - eci_official|
    - abs_error_4digit: |eci_4digit - eci_official|
    - rank_error_1digit: |eci_rank_1digit - eci_rank_official|
    - rank_error_4digit: |eci_rank_4digit - eci_rank_official|

    Args:
        trade_1digit_df: 1-digit product trade DataFrame.
        trade_4digit_df: 4-digit product trade DataFrame.
        official_df: Official Harvard rankings DataFrame.
        years: Sequence of years to evaluate. If None, evaluates all overlapping years.
        output_path: Target path to save CSV (default: data/processed/country_validation_panel.csv).
        threshold: RCA threshold (default: 1.0).
        prune: Whether to iteratively prune isolated nodes (default: True).

    Returns:
        DataFrame containing the country-level panel data.
    """
    common_years = sorted(
        set(trade_1digit_df["year"].unique())
        .intersection(set(trade_4digit_df["year"].unique()))
        .intersection(set(official_df["year"].unique()))
    )
    if years is not None:
        eval_years = [y for y in years if y in common_years]
    else:
        eval_years = common_years

    panel_records: list[pd.DataFrame] = []
    for yr in eval_years:
        try:
            _, df1 = validate_year(trade_1digit_df, official_df, year=yr, threshold=threshold, prune=prune)
            _, df4 = validate_year(trade_4digit_df, official_df, year=yr, threshold=threshold, prune=prune)

            sub1 = df1[["country_iso3_code", "eci_numpy", "eci_rank_numpy"]].rename(
                columns={"eci_numpy": "eci_1digit", "eci_rank_numpy": "eci_rank_1digit"}
            )
            sub4 = df4[["country_iso3_code", "eci_numpy", "eci_rank_numpy", "eci_hs92", "eci_rank_hs92"]].rename(
                columns={
                    "eci_numpy": "eci_4digit",
                    "eci_rank_numpy": "eci_rank_4digit",
                    "eci_hs92": "eci_official",
                    "eci_rank_hs92": "eci_rank_official",
                }
            )

            merged_yr = pd.merge(sub1, sub4, on="country_iso3_code", how="inner")
            merged_yr.insert(0, "year", yr)

            merged_yr["abs_error_1digit"] = (merged_yr["eci_1digit"] - merged_yr["eci_official"]).abs()
            merged_yr["abs_error_4digit"] = (merged_yr["eci_4digit"] - merged_yr["eci_official"]).abs()
            merged_yr["rank_error_1digit"] = (merged_yr["eci_rank_1digit"] - merged_yr["eci_rank_official"]).abs()
            merged_yr["rank_error_4digit"] = (merged_yr["eci_rank_4digit"] - merged_yr["eci_rank_official"]).abs()

            panel_records.append(merged_yr)
        except (ValueError, KeyError, FileNotFoundError, IndexError) as exc:
            warnings.warn(f"Failed country validation panel for year {yr}: {exc}", UserWarning, stacklevel=2)
            continue

    if panel_records:
        panel_df = pd.concat(panel_records, ignore_index=True)
    else:
        panel_df = pd.DataFrame()

    if output_path is not None and not panel_df.empty:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        panel_df.to_csv(out_p, index=False)

    return panel_df


def evaluate_rca_threshold_sensitivity(
    trade_df: pd.DataFrame,
    official_df: pd.DataFrame,
    year: int = 2020,
    thresholds: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
    prune: bool = True,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """Evaluate spectral ECI sensitivity and validation performance across RCA cut-off thresholds.

    Calculates how varying Balassa's binarization threshold affects bipartite network density,
    spectral gap (lambda2), retained country/product counts, and validation agreement with
    official Harvard Growth Lab benchmarks (Pearson r, Spearman rho, Rank MAE, Score MAE).

    Args:
        trade_df: DataFrame containing trade records with country_iso3_code, product_hs92_code,
            year, and export_value columns.
        official_df: Official Harvard rankings DataFrame.
        year: Target year to evaluate (default: 2020).
        thresholds: Sequence of RCA cut-off thresholds to test (default: (0.25, 0.5, ..., 2.0)).
        prune: Whether to iteratively prune isolated nodes (default: True).
        output_path: Optional path to save resulting DataFrame as CSV.

    Returns:
        DataFrame summarizing metrics across the evaluated RCA thresholds.
    """
    df_year = trade_df[trade_df["year"] == year]
    if df_year.empty:
        raise ValueError(f"No trade records found for year {year} in trade_df.")

    off_df = official_df.copy()
    if "year" in off_df.columns:
        off_df = off_df[off_df["year"] == year]

    # Compute continuous export matrix and RCA once for performance
    X, countries, products = pivot_trade_data(df_year, target_year=year)
    rca_matrix = compute_rca(X)

    records: list[dict[str, Any]] = []

    for tau in thresholds:
        try:
            M_raw = threshold_rca(rca_matrix, threshold=float(tau))
            if prune:
                M, p_countries, p_products, p_X, p_rca = prune_isolated_nodes(
                    M_raw, countries, products, X=X, rca=rca_matrix
                )
            else:
                M, p_countries, p_products, p_X, p_rca = (
                    M_raw,
                    list(countries),
                    list(products),
                    X,
                    rca_matrix,
                )

            if len(p_countries) < 2 or len(p_products) < 2:
                records.append({
                    "rca_threshold": float(tau),
                    "year": year,
                    "num_countries": len(p_countries),
                    "num_products": len(p_products),
                    "network_density": 0.0,
                    "lambda2": np.nan,
                    "overlapping_countries": 0,
                    "pearson_r": np.nan,
                    "pearson_pvalue": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_pvalue": np.nan,
                    "mae_score": np.nan,
                    "mae_rank": np.nan,
                })
                continue

            network = BipartiteNetwork(
                M=M,
                rca=p_rca if p_rca is not None else rca_matrix,
                X=p_X if p_X is not None else X,
                countries=p_countries,
                products=p_products,
                year=year,
            )

            spec_res = solve_spectral_complexity(network)
            merged = merge_eci_with_ground_truth(spec_res, off_df, target_year=year)

            if len(merged) >= 2:
                metrics = compute_validation_metrics(merged, year=year)
                n_density = float(np.count_nonzero(M)) / max(len(p_countries) * len(p_products), 1)
                records.append({
                    "rca_threshold": float(tau),
                    "year": year,
                    "num_countries": len(p_countries),
                    "num_products": len(p_products),
                    "network_density": n_density,
                    "lambda2": float(spec_res.lambda2),
                    "overlapping_countries": metrics.num_countries,
                    "pearson_r": metrics.pearson_r,
                    "pearson_pvalue": metrics.pearson_pvalue,
                    "spearman_rho": metrics.spearman_rho,
                    "spearman_pvalue": metrics.spearman_pvalue,
                    "mae_score": metrics.mae_score,
                    "mae_rank": metrics.mae_rank,
                })
            else:
                records.append({
                    "rca_threshold": float(tau),
                    "year": year,
                    "num_countries": len(p_countries),
                    "num_products": len(p_products),
                    "network_density": float(np.count_nonzero(M)) / max(len(p_countries) * len(p_products), 1),
                    "lambda2": float(spec_res.lambda2),
                    "overlapping_countries": len(merged),
                    "pearson_r": np.nan,
                    "pearson_pvalue": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_pvalue": np.nan,
                    "mae_score": np.nan,
                    "mae_rank": np.nan,
                })
        except Exception as exc:
            warnings.warn(f"Sensitivity evaluation failed for threshold {tau}: {exc}", UserWarning, stacklevel=2)
            records.append({
                "rca_threshold": float(tau),
                "year": year,
                "num_countries": 0,
                "num_products": 0,
                "network_density": 0.0,
                "lambda2": np.nan,
                "overlapping_countries": 0,
                "pearson_r": np.nan,
                "pearson_pvalue": np.nan,
                "spearman_rho": np.nan,
                "spearman_pvalue": np.nan,
                "mae_score": np.nan,
                "mae_rank": np.nan,
            })

    sensitivity_df = pd.DataFrame(records)

    if output_path is not None and not sensitivity_df.empty:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sensitivity_df.to_csv(out_p, index=False)

    return sensitivity_df


