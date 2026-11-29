"""Unit and integration tests for validation module."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.matrix_builder import AnalysisParams
from src.spectral_solver import SpectralResults
from src.validation import (
    AggregationComparison,
    ValidationMetrics,
    compute_validation_metrics,
    evaluate_rca_threshold_sensitivity,
    generate_aggregation_comparison_report,
    generate_country_validation_panel,
    load_official_rankings,
    merge_eci_with_ground_truth,
    quantify_aggregation_loss,
    validate_across_years,
    validate_year,
)


class TestValidation(unittest.TestCase):
    """Test suite for Phase 4 ground-truth validation."""

    def setUp(self) -> None:
        self.params = AnalysisParams()
        self.raw_1digit_path = self.params.raw_data_path
        self.raw_4digit_path = self.params.raw_data_4digit_path
        self.official_path = self.params.official_rankings_path

        # Synthetic official rankings
        self.synthetic_official = pd.DataFrame([
            {"country_iso3_code": "USA", "year": 2020, "in_rankings": True, "eci_hs92": 1.5, "eci_rank_hs92": 1},
            {"country_iso3_code": "DEU", "year": 2020, "in_rankings": True, "eci_hs92": 1.2, "eci_rank_hs92": 2},
            {"country_iso3_code": "JPN", "year": 2020, "in_rankings": True, "eci_hs92": 0.8, "eci_rank_hs92": 3},
            {"country_iso3_code": "TUR", "year": 2020, "in_rankings": True, "eci_hs92": -0.2, "eci_rank_hs92": 4},
            {"country_iso3_code": "NGA", "year": 2020, "in_rankings": True, "eci_hs92": -1.3, "eci_rank_hs92": 5},
            {"country_iso3_code": "XYZ", "year": 2020, "in_rankings": False, "eci_hs92": -2.0, "eci_rank_hs92": 6},
        ])

    def test_load_official_rankings_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_official_rankings("non_existent_file.csv")

    def test_load_official_rankings_missing_columns(self) -> None:
        import tempfile
        dummy_df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4]})
        with tempfile.TemporaryDirectory() as tmp_dir:
            dummy_path = Path(tmp_dir) / "dummy_rankings.csv"
            dummy_df.to_csv(dummy_path, index=False)
            with self.assertRaises(ValueError):
                load_official_rankings(dummy_path)

    def test_load_official_rankings_real_file(self) -> None:
        if not self.official_path.exists():
            self.skipTest("Official rankings benchmark file not present.")

        df = load_official_rankings(self.official_path, target_year=2020)
        self.assertFalse(df.empty)
        self.assertEqual(df["year"].nunique(), 1)
        self.assertEqual(df["year"].iloc[0], 2020)
        self.assertIn("country_iso3_code", df.columns)
        self.assertIn("eci_hs92", df.columns)
        self.assertIn("eci_rank_hs92", df.columns)
        # All country codes must be uppercase strings of length 3
        self.assertTrue(all(len(c) == 3 for c in df["country_iso3_code"]))

    def test_merge_eci_with_ground_truth_formats(self) -> None:
        # 1. From dictionary
        comp_dict = {"USA": 1.4, "DEU": 1.1, "JPN": 0.9, "TUR": -0.1, "NGA": -1.2}
        merged_dict = merge_eci_with_ground_truth(comp_dict, self.synthetic_official, target_year=2020)
        self.assertEqual(len(merged_dict), 5)
        self.assertIn("eci_rank_numpy", merged_dict.columns)
        self.assertEqual(merged_dict.iloc[0]["country_iso3_code"], "USA")
        self.assertEqual(merged_dict.iloc[0]["eci_rank_numpy"], 1)

        # 2. From Series
        comp_series = pd.Series(comp_dict)
        merged_series = merge_eci_with_ground_truth(comp_series, self.synthetic_official, target_year=2020)
        self.assertEqual(len(merged_series), 5)

        # 3. From SpectralResults
        spec_res = SpectralResults(
            eci=np.array([1.4, 1.1, 0.9, -0.1, -1.2]),
            pci=np.zeros(2),
            lambda2=0.25,
            countries=["USA", "DEU", "JPN", "TUR", "NGA"],
            products=["P1", "P2"],
            year=2020,
        )
        merged_spec = merge_eci_with_ground_truth(spec_res, self.synthetic_official)
        self.assertEqual(len(merged_spec), 5)
        self.assertEqual(merged_spec.iloc[0]["country_iso3_code"], "USA")

    def test_merge_eci_with_ground_truth_empty_overlap(self) -> None:
        comp_dict = {"NONEXISTENT_1": 1.0, "NONEXISTENT_2": 2.0}
        merged = merge_eci_with_ground_truth(comp_dict, self.synthetic_official, target_year=2020)
        self.assertTrue(merged.empty)

    def test_compute_validation_metrics_perfect_correlation(self) -> None:
        df = pd.DataFrame({
            "country_iso3_code": ["A", "B", "C", "D"],
            "year": [2020, 2020, 2020, 2020],
            "eci_numpy": [2.0, 1.0, -1.0, -2.0],
            "eci_hs92": [2.0, 1.0, -1.0, -2.0],
            "eci_rank_numpy": [1, 2, 3, 4],
            "eci_rank_hs92": [1, 2, 3, 4],
        })
        metrics = compute_validation_metrics(df)
        self.assertEqual(metrics.num_countries, 4)
        self.assertEqual(metrics.year, 2020)
        self.assertAlmostEqual(metrics.pearson_r, 1.0, places=6)
        self.assertAlmostEqual(metrics.spearman_rho, 1.0, places=6)
        self.assertAlmostEqual(metrics.mae_score, 0.0, places=6)
        self.assertAlmostEqual(metrics.mae_rank, 0.0, places=6)

    def test_compute_validation_metrics_negative_correlation(self) -> None:
        df = pd.DataFrame({
            "country_iso3_code": ["A", "B", "C", "D"],
            "year": [2020, 2020, 2020, 2020],
            "eci_numpy": [2.0, 1.0, -1.0, -2.0],
            "eci_hs92": [-2.0, -1.0, 1.0, 2.0],
            "eci_rank_numpy": [1, 2, 3, 4],
            "eci_rank_hs92": [4, 3, 2, 1],
        })
        metrics = compute_validation_metrics(df, standardize_common=True)
        self.assertAlmostEqual(metrics.pearson_r, -1.0, places=6)
        self.assertAlmostEqual(metrics.spearman_rho, -1.0, places=6)
        # Standardized: std = sqrt(2.5), standardized MAE = 3.0 / sqrt(2.5)
        self.assertAlmostEqual(metrics.mae_score, 3.0 / np.sqrt(2.5), places=6)
        self.assertAlmostEqual(metrics.mae_rank, 2.0, places=6)

        # Unstandardized check
        metrics_raw = compute_validation_metrics(df, standardize_common=False)
        self.assertAlmostEqual(metrics_raw.mae_score, 3.0, places=6)

    def test_compute_validation_metrics_too_few_countries(self) -> None:
        df = pd.DataFrame({
            "country_iso3_code": ["A"],
            "year": [2020],
            "eci_numpy": [1.0],
            "eci_hs92": [1.0],
            "eci_rank_numpy": [1],
            "eci_rank_hs92": [1],
        })
        with self.assertRaises(ValueError):
            compute_validation_metrics(df)

    def test_quantify_aggregation_loss(self) -> None:
        m1 = ValidationMetrics(
            year=2020,
            num_countries=140,
            pearson_r=0.74,
            pearson_pvalue=1e-10,
            spearman_rho=0.74,
            spearman_pvalue=1e-10,
            mae_score=0.57,
            mae_rank=25.0,
        )
        m4 = ValidationMetrics(
            year=2020,
            num_countries=140,
            pearson_r=0.96,
            pearson_pvalue=1e-30,
            spearman_rho=0.98,
            spearman_pvalue=1e-30,
            mae_score=0.20,
            mae_rank=8.0,
        )
        comp = quantify_aggregation_loss(m1, m4)
        self.assertAlmostEqual(comp.delta_pearson_r, 0.22, places=6)
        self.assertAlmostEqual(comp.delta_spearman_rho, 0.24, places=6)
        self.assertAlmostEqual(comp.delta_mae_score, 0.37, places=6)
        self.assertAlmostEqual(comp.delta_mae_rank, 17.0, places=6)

        d = comp.to_dict()
        self.assertEqual(d["year"], 2020)
        self.assertIn("delta_pearson_r", d)

    def test_quantify_aggregation_loss_year_mismatch(self) -> None:
        m1 = ValidationMetrics(2019, 100, 0.7, 0.0, 0.7, 0.0, 0.5, 20.0)
        m4 = ValidationMetrics(2020, 100, 0.9, 0.0, 0.9, 0.0, 0.2, 10.0)
        with self.assertRaises(ValueError):
            quantify_aggregation_loss(m1, m4)

    def test_merge_eci_with_ground_truth_standardization(self) -> None:
        """Verify that merge_eci_with_ground_truth standardizes both series on the common population."""
        # Create computed ECI with 4 countries
        computed = pd.DataFrame({
            "country_iso3_code": ["USA", "DEU", "JPN", "TUR"],
            "eci_numpy": [10.0, 5.0, 0.0, -5.0],
        })
        # Synthetic official rankings has USA, DEU, JPN, TUR, NGA, XYZ
        merged = merge_eci_with_ground_truth(
            computed, self.synthetic_official, target_year=2020, standardize_common=True
        )

        self.assertEqual(len(merged), 4)

        # Standardized on common subset: mean ≈ 0, std ≈ 1
        np.testing.assert_almost_equal(float(merged["eci_numpy"].mean()), 0.0, decimal=6)
        np.testing.assert_almost_equal(float(merged["eci_numpy"].std(ddof=0)), 1.0, decimal=6)
        np.testing.assert_almost_equal(float(merged["eci_hs92"].mean()), 0.0, decimal=6)
        np.testing.assert_almost_equal(float(merged["eci_hs92"].std(ddof=0)), 1.0, decimal=6)

        # Common subset ranks should span 1 to 4
        self.assertCountEqual(list(merged["eci_rank_numpy"]), [1, 2, 3, 4])
        self.assertCountEqual(list(merged["eci_rank_hs92"]), [1, 2, 3, 4])

    def test_real_benchmark_validation_and_aggregation_loss(self) -> None:
        """Benchmark computed spectral ECI against official Harvard Atlas ground truth.

        Threshold Calibrations & Rationale:
        - 4-digit pearson_r > 0.95: Spectral 2nd eigenvector captures over 96% linear
          correlation with official rankings (empirical: ~0.964 in 2020).
        - 4-digit spearman_rho > 0.97: Monotonic rank alignment exceeds 97.5% (empirical: ~0.977 in 2020).
        - 4-digit mae_score < 0.22: Following population-level standardization on the common overlapping
          countries (mean=0, std=1 for both), the average continuous score discrepancy is ~0.196
          (calibrated bound < 0.22 ensures tight tracking without overfitting).
        - 4-digit mae_rank < 10.0: The mean absolute rank displacement across ~145 countries is
          only ~6.4 positions, confirming near-identical ordinal ordering.
        - delta_mae_score > 0.30: Collapsing ~1240 categories to 1-digit macro-sectors inflates
          standardized error from ~0.196 to ~0.564, yielding an error reduction > 0.35.
        - delta_mae_rank > 10.0: 4-digit data improves ordinal rank accuracy by over 16 rank positions.
        """
        if not (self.official_path.exists() and self.raw_1digit_path.exists() and self.raw_4digit_path.exists()):
            self.skipTest("One or more required dataset files are missing.")

        target_year = 2020
        official_df = load_official_rankings(self.official_path)

        # 1-digit validation
        df_1 = pd.read_csv(self.raw_1digit_path)
        metrics_1, _ = validate_year(df_1, official_df, year=target_year)

        # 4-digit validation (read only target_year to be fast)
        df_4 = pd.read_csv(self.raw_4digit_path, low_memory=False)
        metrics_4, _ = validate_year(df_4, official_df, year=target_year)

        # Verify 1-digit metrics
        self.assertGreater(metrics_1.pearson_r, 0.70)
        self.assertGreater(metrics_1.spearman_rho, 0.70)

        # Verify 4-digit high-resolution spectral separation
        self.assertGreater(metrics_4.pearson_r, 0.95)
        self.assertGreater(metrics_4.spearman_rho, 0.97)
        self.assertLess(metrics_4.mae_score, 0.22)
        self.assertLess(metrics_4.mae_rank, 10.0)

        # Verify information loss
        comp = quantify_aggregation_loss(metrics_1, metrics_4)
        self.assertGreater(comp.delta_pearson_r, 0.20)
        self.assertGreater(comp.delta_spearman_rho, 0.20)
        self.assertGreater(comp.delta_mae_score, 0.30)
        self.assertGreater(comp.delta_mae_rank, 10.0)

    def test_validate_across_years(self) -> None:
        if not (self.official_path.exists() and self.raw_1digit_path.exists()):
            self.skipTest("Required dataset files not present.")

        official_df = load_official_rankings(self.official_path)
        df_1 = pd.read_csv(self.raw_1digit_path)

        test_years = [2018, 2019, 2020]
        summary_df = validate_across_years(df_1, official_df, years=test_years)

        self.assertEqual(len(summary_df), 3)
        self.assertEqual(list(summary_df["year"]), test_years)
        self.assertTrue(all(summary_df["num_countries"] > 100))
        self.assertTrue(all(summary_df["pearson_r"] > 0.65))

    def test_generate_reports_and_save_csv(self) -> None:
        if not (self.official_path.exists() and self.raw_1digit_path.exists() and self.raw_4digit_path.exists()):
            self.skipTest("Required dataset files not present.")

        import tempfile

        official_df = load_official_rankings(self.official_path)
        df_1 = pd.read_csv(self.raw_1digit_path)
        df_4 = pd.read_csv(self.raw_4digit_path, low_memory=False)

        test_years = [2020]

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_report_path = Path(tmpdir) / "test_report.csv"
            temp_panel_path = Path(tmpdir) / "test_panel.csv"

            report_df = generate_aggregation_comparison_report(
                df_1, df_4, official_df, years=test_years, output_path=temp_report_path
            )
            self.assertTrue(temp_report_path.exists())
            self.assertEqual(len(report_df), 1)
            self.assertIn("delta_pearson_r", report_df.columns)
            self.assertIn("delta_spearman_rho", report_df.columns)

            panel_df = generate_country_validation_panel(
                df_1, df_4, official_df, years=test_years, output_path=temp_panel_path
            )
            self.assertTrue(temp_panel_path.exists())
            self.assertFalse(panel_df.empty)
            self.assertIn("eci_1digit", panel_df.columns)
            self.assertIn("eci_4digit", panel_df.columns)
            self.assertIn("eci_official", panel_df.columns)
            self.assertIn("abs_error_4digit", panel_df.columns)

    def test_rank_basis_options(self) -> None:
        comp_df = pd.DataFrame({
            "country_iso3_code": ["USA", "DEU", "TUR"],
            "eci_numpy": [1.5, 0.0, -1.5],
        })
        official_df = pd.DataFrame({
            "country_iso3_code": ["USA", "DEU", "TUR"],
            "year": [2020, 2020, 2020],
            "eci_hs92": [1.2, 0.1, -1.1],
            "eci_rank_hs92": [1, 2, 3],
        })
        merged = merge_eci_with_ground_truth(comp_df, official_df, target_year=2020)
        self.assertIn("eci_rank_hs92_published", merged.columns)
        self.assertIn("eci_rank_hs92_common", merged.columns)

        m_common = compute_validation_metrics(merged, rank_basis="common")
        m_published = compute_validation_metrics(merged, rank_basis="published")
        self.assertEqual(m_common.mae_rank, 0.0)
        self.assertEqual(m_published.mae_rank, 0.0)

    def test_evaluate_rca_threshold_sensitivity(self) -> None:
        synthetic_trade = pd.DataFrame([
            {"country_iso3_code": "USA", "product_hs92_code": "P1", "year": 2020, "export_value": 1000.0},
            {"country_iso3_code": "USA", "product_hs92_code": "P2", "year": 2020, "export_value": 500.0},
            {"country_iso3_code": "DEU", "product_hs92_code": "P1", "year": 2020, "export_value": 200.0},
            {"country_iso3_code": "DEU", "product_hs92_code": "P2", "year": 2020, "export_value": 800.0},
            {"country_iso3_code": "JPN", "product_hs92_code": "P2", "year": 2020, "export_value": 600.0},
            {"country_iso3_code": "JPN", "product_hs92_code": "P3", "year": 2020, "export_value": 1200.0},
            {"country_iso3_code": "TUR", "product_hs92_code": "P3", "year": 2020, "export_value": 400.0},
            {"country_iso3_code": "TUR", "product_hs92_code": "P1", "year": 2020, "export_value": 300.0},
        ])
        thresholds = [0.5, 1.0, 1.5]
        sens_df = evaluate_rca_threshold_sensitivity(
            trade_df=synthetic_trade,
            official_df=self.synthetic_official,
            year=2020,
            thresholds=thresholds,
            prune=True,
        )
        self.assertEqual(len(sens_df), 3)
        self.assertIn("rca_threshold", sens_df.columns)
        self.assertIn("pearson_r", sens_df.columns)
        self.assertIn("spearman_rho", sens_df.columns)
        self.assertIn("mae_rank", sens_df.columns)
        self.assertIn("network_density", sens_df.columns)
        self.assertIn("lambda2", sens_df.columns)
        self.assertTrue((sens_df["rca_threshold"] == thresholds).all())


if __name__ == "__main__":
    unittest.main()


