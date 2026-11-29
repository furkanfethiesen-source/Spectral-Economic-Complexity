"""Unit and integration tests for the pipeline module."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.pipeline import run_pipeline


class TestPipeline(unittest.TestCase):
    """Test suite for the end-to-end pipeline runner."""

    def setUp(self) -> None:
        # Create a minimal synthetic trade dataset
        self.trade_data = pd.DataFrame({
            "country_iso3_code": ["USA", "USA", "DEU", "DEU", "TUR", "TUR"],
            "product_hs92_code": ["8471", "8517", "8471", "8703", "8517", "8703"],
            "year": [2020, 2020, 2020, 2020, 2020, 2020],
            "export_value": [1000.0, 800.0, 1200.0, 1500.0, 400.0, 600.0],
        })

    def test_run_pipeline_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            trade_csv = tmp_path / "trade.csv"
            out_dir = tmp_path / "output"

            self.trade_data.to_csv(trade_csv, index=False)

            results = run_pipeline(
                year=2020,
                digits=4,
                data_path=trade_csv,
                official_path=tmp_path / "nonexistent_official.csv",
                output_dir=out_dir,
                save_outputs=True,
                verbose=False,
            )

            self.assertIn("bipartite", results)
            self.assertIn("spectral", results)
            self.assertIn("topology", results)
            self.assertIsNone(results["validation"])

            # Verify saved files
            eci_file = out_dir / "eci_2020_4digit.csv"
            pci_file = out_dir / "pci_2020_4digit.csv"
            summary_file = out_dir / "pipeline_summary_2020_4digit.json"

            self.assertTrue(eci_file.exists())
            self.assertTrue(pci_file.exists())
            self.assertTrue(summary_file.exists())

            eci_df = pd.read_csv(eci_file)
            self.assertEqual(len(eci_df), 3)
            self.assertIn("country_iso3_code", eci_df.columns)
            self.assertIn("rank", eci_df.columns)

            with open(summary_file, encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["year"], 2020)
            self.assertEqual(summary["num_countries"], 3)
            self.assertEqual(summary["num_products"], 3)

    def test_run_pipeline_with_sensitivity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            trade_csv = tmp_path / "trade.csv"
            official_csv = tmp_path / "official.csv"
            out_dir = tmp_path / "output"

            self.trade_data.to_csv(trade_csv, index=False)
            official_df = pd.DataFrame([
                {"country_iso3_code": "USA", "year": 2020, "in_rankings": True, "eci_hs92": 1.5, "eci_rank_hs92": 1},
                {"country_iso3_code": "DEU", "year": 2020, "in_rankings": True, "eci_hs92": 1.2, "eci_rank_hs92": 2},
                {"country_iso3_code": "TUR", "year": 2020, "in_rankings": True, "eci_hs92": -0.2, "eci_rank_hs92": 3},
            ])
            official_df.to_csv(official_csv, index=False)

            results = run_pipeline(
                year=2020,
                digits=4,
                data_path=trade_csv,
                official_path=official_csv,
                output_dir=out_dir,
                save_outputs=True,
                verbose=False,
                run_sensitivity=True,
                rca_thresholds=[0.5, 1.0, 1.5],
            )

            self.assertIn("sensitivity", results)
            self.assertIsNotNone(results["sensitivity"])
            sens_file = out_dir / "rca_sensitivity_analysis_2020_4digit.csv"
            self.assertTrue(sens_file.exists())
            df_sens = pd.read_csv(sens_file)
            self.assertEqual(len(df_sens), 3)


if __name__ == "__main__":
    unittest.main()

