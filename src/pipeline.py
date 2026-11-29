"""End-to-end CLI pipeline for Spectral Economic Complexity analysis.

Executes data loading, bipartite network construction, symmetric spectral solving,
product space network topology analysis, and Harvard benchmark validation.
Outputs clean CSV and JSON reports to the designated output directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.matrix_builder import AnalysisParams, build_bipartite_network
from src.network_topology import analyze_network_topology
from src.spectral_solver import solve_spectral_complexity
from src.validation import (
    compute_validation_metrics,
    evaluate_rca_threshold_sensitivity,
    load_official_rankings,
    merge_eci_with_ground_truth,
)


def run_pipeline(
    year: int = 2020,
    digits: int = 4,
    rca_threshold: float = 1.0,
    prune_isolated: bool = True,
    data_path: Path | str | None = None,
    official_path: Path | str | None = None,
    output_dir: Path | str = Path("data/processed"),
    save_outputs: bool = True,
    verbose: bool = True,
    run_sensitivity: bool = False,
    rca_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end spectral economic complexity pipeline for a target year.

    Args:
        year: Year to analyze (e.g., 2020).
        digits: HS product aggregation level (1 or 4, default: 4).
        rca_threshold: Balassa RCA binarization threshold (default: 1.0).
        prune_isolated: Whether to iteratively prune isolated nodes (default: True).
        data_path: Optional explicit path to trade CSV file. If None, defaults based on digits.
        official_path: Optional path to Harvard benchmark CSV.
        output_dir: Directory where processed reports will be saved.
        save_outputs: Whether to export ECI, PCI, topology, and validation files to output_dir.
        verbose: Print progress messages.

    Returns:
        Dictionary of results containing bipartite network, spectral results, topology, and validation.
    """
    params = AnalysisParams(rca_threshold=rca_threshold)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if data_path:
        target_data_path = Path(data_path)
    elif digits == 1:
        target_data_path = params.raw_data_path
    else:
        target_data_path = params.raw_data_4digit_path

    target_official_path = Path(official_path) if official_path else params.official_rankings_path

    if verbose:
        print(f"=== Spectral Economic Complexity Pipeline (Year: {year}, HS {digits}-digit) ===")
        print(f"Loading trade data from: {target_data_path}")

    # 1. Load trade data and build bipartite network
    trade_df = pd.read_csv(target_data_path, dtype={"product_hs92_code": str})
    bipartite = build_bipartite_network(
        df=trade_df,
        target_year=year,
        threshold=rca_threshold,
        prune=prune_isolated,
    )
    if verbose:
        print(f"Bipartite network built: {len(bipartite.countries)} countries, {len(bipartite.products)} products.")

    # 2. Symmetric spectral decomposition
    spectral_res = solve_spectral_complexity(bipartite)
    if verbose:
        print(f"Spectral complexity solved: lambda2 = {spectral_res.lambda2:.4f}")
        top_countries = sorted(zip(spectral_res.countries, spectral_res.eci), key=lambda x: x[1], reverse=True)[:5]
        print("Top 5 Complex Economies:", ", ".join(f"{c} ({v:.2f})" for c, v in top_countries))

    # 3. Product space topology
    topology_res = analyze_network_topology(bipartite, pci=spectral_res.pci)
    if verbose:
        print(f"Product space backbone: {topology_res.num_connected_components} connected component(s).")

    # 4. Harvard benchmark validation
    validation_metrics = None
    merged_df = None
    if target_official_path.exists():
        official_df = load_official_rankings(target_official_path, target_year=year)
        merged_df = merge_eci_with_ground_truth(spectral_res, official_df)
        if not merged_df.empty:
            validation_metrics = compute_validation_metrics(merged_df, year=year)
            if verbose:
                print(f"Validation against Harvard Atlas: Pearson r = {validation_metrics.pearson_r:.4f}, "
                      f"Spearman rho = {validation_metrics.spearman_rho:.4f}, "
                      f"Rank MAE = {validation_metrics.mae_rank:.2f}")

    # 5. RCA threshold sensitivity analysis if requested
    sensitivity_df = None
    if run_sensitivity:
        if verbose:
            print("Evaluating RCA threshold sensitivity sweep...")
        thresholds_to_test = (
            rca_thresholds
            if rca_thresholds is not None
            else (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
        )
        if target_official_path.exists():
            official_df = load_official_rankings(target_official_path, target_year=year)
            sensitivity_df = evaluate_rca_threshold_sensitivity(
                trade_df=trade_df,
                official_df=official_df,
                year=year,
                thresholds=thresholds_to_test,
                prune=prune_isolated,
                output_path=(out_dir / f"rca_sensitivity_analysis_{year}_{digits}digit.csv") if save_outputs else None,
            )
            if save_outputs and year == 2020 and digits == 4:
                sensitivity_df.to_csv(out_dir / "rca_sensitivity_analysis.csv", index=False)
            if verbose:
                print(f"RCA sensitivity analysis completed for {len(thresholds_to_test)} thresholds.")

    # 6. Save outputs if requested
    if save_outputs:
        eci_df = pd.DataFrame({
            "country_iso3_code": spectral_res.countries,
            "eci": spectral_res.eci,
        })
        eci_df["rank"] = eci_df["eci"].rank(ascending=False, method="min").astype(int)
        eci_df = eci_df.sort_values("rank").reset_index(drop=True)
        eci_df.to_csv(out_dir / f"eci_{year}_{digits}digit.csv", index=False)

        pci_df = pd.DataFrame({
            "product_hs92_code": spectral_res.products,
            "pci": spectral_res.pci,
        })
        pci_df["rank"] = pci_df["pci"].rank(ascending=False, method="min").astype(int)
        pci_df = pci_df.sort_values("rank").reset_index(drop=True)
        pci_df.to_csv(out_dir / f"pci_{year}_{digits}digit.csv", index=False)

        summary = {
            "year": year,
            "digits": digits,
            "num_countries": len(spectral_res.countries),
            "num_products": len(spectral_res.products),
            "lambda2": spectral_res.lambda2,
            "product_space_components": topology_res.num_connected_components,
        }
        if validation_metrics is not None:
            summary["validation"] = validation_metrics.to_dict()
        if sensitivity_df is not None and not sensitivity_df.empty:
            summary["rca_sensitivity"] = {
                "thresholds_tested": [float(t) for t in sensitivity_df["rca_threshold"].tolist()],
                "spearman_rho_range": [float(sensitivity_df["spearman_rho"].min()), float(sensitivity_df["spearman_rho"].max())],
                "mae_rank_range": [float(sensitivity_df["mae_rank"].min()), float(sensitivity_df["mae_rank"].max())],
            }

        with open(out_dir / f"pipeline_summary_{year}_{digits}digit.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if verbose:
            print(f"Artifacts saved to: {out_dir.resolve()}")

    return {
        "bipartite": bipartite,
        "spectral": spectral_res,
        "topology": topology_res,
        "validation": validation_metrics,
        "merged_df": merged_df,
        "sensitivity": sensitivity_df,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Spectral Economic Complexity end-to-end reproducible CLI pipeline."
    )
    parser.add_argument("--year", type=int, default=2020, help="Analysis year (default: 2020).")
    parser.add_argument("--years", type=int, nargs="+", default=None, help="List of years to process sequentially.")
    parser.add_argument("--digits", type=int, choices=[1, 4], default=4, help="Product aggregation level (default: 4).")
    parser.add_argument("--threshold", type=float, default=1.0, help="Balassa RCA threshold (default: 1.0).")
    parser.add_argument("--no-prune", dest="prune", action="store_false", help="Disable isolated node pruning.")
    parser.add_argument("--data-path", type=str, default=None, help="Custom path to raw trade CSV.")
    parser.add_argument("--official-path", type=str, default=None, help="Custom path to official rankings CSV.")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory for reports.")
    parser.add_argument("--sensitivity", action="store_true", help="Run RCA threshold sensitivity analysis sweep.")
    parser.add_argument("--sensitivity-thresholds", type=float, nargs="+", default=None, help="Custom RCA thresholds for sensitivity sweep.")
    parser.add_argument("--export-figures", action="store_true", help="Re-generate all publication figures.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    target_years = args.years if args.years is not None else [args.year]

    try:
        for yr in target_years:
            run_pipeline(
                year=yr,
                digits=args.digits,
                rca_threshold=args.threshold,
                prune_isolated=args.prune,
                data_path=args.data_path,
                official_path=args.official_path,
                output_dir=args.output_dir,
                run_sensitivity=args.sensitivity,
                rca_thresholds=args.sensitivity_thresholds,
            )

        if args.export_figures:
            print("Triggering figure generation suite...")
            import subprocess
            subprocess.run([sys.executable, "scripts/generate_all_notebooks.py"], check=True)

        return 0
    except Exception as exc:
        print(f"Error running pipeline: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
