"""
Tests for ETL pipeline.
"""
import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "etl"))

import pandas as pd
import numpy as np
import pytest


class TestExtract:
    def test_extract_all_returns_dict(self):
        from etl.extract import extract_all
        result = extract_all()
        assert isinstance(result, dict)
        expected_keys = {"fifa", "uefa", "transfermarkt", "fbref", "understat"}
        assert expected_keys.issubset(result.keys())

    def test_extract_all_dataframes(self):
        from etl.extract import extract_all
        result = extract_all()
        for name, df in result.items():
            assert isinstance(df, pd.DataFrame), f"{name} is not a DataFrame"

    def test_extract_fifa_has_expected_columns(self):
        from etl.sources.fifa import fetch_fifa_data
        df = fetch_fifa_data()
        if not df.empty:
            expected = {"player_id", "player_name", "position", "goals", "assists"}
            assert expected.issubset(df.columns)

    def test_extract_transfermarkt_has_expected_columns(self):
        from etl.sources.transfermarkt import fetch_transfermarkt_data
        df = fetch_transfermarkt_data()
        if not df.empty:
            expected = {"player_id", "transfer_fee_eur", "transfer_type", "transfer_date"}
            assert expected.issubset(df.columns)


class TestTransform:
    def test_run_all_transformations_returns_dict(self):
        raw = {
            "fifa": pd.DataFrame(),
            "uefa": pd.DataFrame(),
            "transfermarkt": pd.DataFrame(),
            "fbref": pd.DataFrame(),
            "understat": pd.DataFrame(),
        }
        from etl.transform import run_all_transformations
        result = run_all_transformations(raw)
        expected_keys = {
            "player_stats", "team_stats", "injuries", "transfers",
            "contracts", "market_values", "youth_players"
        }
        assert expected_keys.issubset(result.keys()), f"Missing keys: {expected_keys - result.keys()}"

    def test_normalize_player_stats_with_data(self):
        fifa_df = pd.DataFrame({
            "player_id": [1, 2],
            "player_name": ["Player A", "Player B"],
            "goals": [10, 5],
            "assists": [3, 8],
            "minutes_played": [900, 1200],
            "yellow_cards": [2, 1],
            "red_cards": [0, 0],
            "rating": [7.5, 8.0],
        })
        raw = {
            "fifa": fifa_df,
            "uefa": pd.DataFrame(),
            "transfermarkt": pd.DataFrame(),
            "fbref": pd.DataFrame(),
            "understat": pd.DataFrame(),
        }
        from etl.transform import normalize_player_stats
        result = normalize_player_stats(raw)
        assert len(result) == 2
        assert "player_id" in result.columns
        assert "goals" in result.columns
        assert result["goals"].iloc[0] == 10

    def test_normalize_transfers_with_data(self):
        tm_df = pd.DataFrame({
            "player_id": [1, 2],
            "club_from_id": [10, 20],
            "club_to_id": [30, 40],
            "transfer_date": ["2024-01-01", "2024-06-01"],
            "transfer_fee_eur": [50000000, 20000000],
            "transfer_type": ["permanent", "loan"],
        })
        raw = {"transfermarkt": tm_df}
        from etl.transform import normalize_transfers
        result = normalize_transfers(raw)
        assert len(result) == 2
        assert result["transfer_fee_eur"].iloc[0] == 50000000

    def test_normalize_injuries_with_data(self):
        tm_df = pd.DataFrame({
            "player_id": [1, 2, 3, 4, 5],
            "transfer_date": ["2024-01-01"] * 5,
        })
        raw = {"transfermarkt": tm_df}
        from etl.transform import normalize_injuries
        result = normalize_injuries(raw)
        assert len(result) > 0
        assert "injury_type" in result.columns
        assert "severity" in result.columns


class TestValidate:
    def test_validate_dataset_empty(self):
        from etl.validate import validate_dataset
        df = pd.DataFrame()
        result = validate_dataset(df, "test")
        assert result["row_count"] == 0
        assert len(result["warnings"]) > 0

    def test_validate_dataset_with_data(self):
        from etl.validate import validate_dataset
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = validate_dataset(df, "test", expected_cols=["a", "b"])
        assert result["row_count"] == 3
        assert len(result["errors"]) == 0

    def test_check_missing_values(self):
        from etl.validate import check_missing_values
        df = pd.DataFrame({"a": [1, None, None], "b": [1, 2, 3]})
        warnings = check_missing_values(df, threshold=50.0)
        col_a_warnings = [w for w in warnings if w["column"] == "a"]
        assert len(col_a_warnings) > 0
        assert col_a_warnings[0]["missing_pct"] > 50


class TestReport:
    def test_generate_etl_report(self):
        from etl.report import generate_etl_report
        raw = {"fifa": pd.DataFrame({"a": [1]})}
        transformed = {"player_stats": pd.DataFrame({"player_id": [1]})}
        report = generate_etl_report(raw, transformed)
        assert report["summary"]["total_sources"] == 1
        assert report["summary"]["total_tables"] == 1
        assert report["summary"]["total_extracted_rows"] == 1
        assert report["summary"]["total_transformed_rows"] == 1

    def test_generate_etl_report_with_output(self):
        from etl.report import generate_etl_report
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = {"fifa": pd.DataFrame({"a": [1]})}
            transformed = {"player_stats": pd.DataFrame({"player_id": [1]})}
            report = generate_etl_report(raw, transformed, output_dir=tmpdir)
            import os
            files = os.listdir(tmpdir)
            assert len(files) > 0
            assert files[0].startswith("etl_report_")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
