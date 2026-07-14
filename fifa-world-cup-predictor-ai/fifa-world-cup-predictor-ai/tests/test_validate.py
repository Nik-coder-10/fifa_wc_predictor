"""
Tests for dataset validation module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.validate import (
    load_all_data, validate_tournament_integrity,
    compute_row_counts, compute_summary_statistics,
    generate_validation_report,
)


class TestLoadAllData:
    def test_returns_dict(self):
        data = load_all_data()
        assert isinstance(data, dict)

    def test_has_expected_keys(self):
        data = load_all_data()
        for key in ["matches", "lineups", "goals", "cards",
                     "substitutions", "penalties", "ratings"]:
            assert key in data

    def test_matches_not_empty(self):
        data = load_all_data()
        assert len(data["matches"]) > 0

    def test_all_dataframes(self):
        data = load_all_data()
        for name, df in data.items():
            assert isinstance(df, pd.DataFrame), f"{name} is not DataFrame"


class TestValidateTournamentIntegrity:
    def test_returns_list(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        assert isinstance(results, list)

    def test_each_result_has_keys(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        for r in results:
            for key in ["year", "host", "winner", "matches_generated",
                         "matches_expected", "errors", "valid"]:
                assert key in r, f"Missing {key}"

    def test_all_22_tournaments(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        assert len(results) == 22

    def test_years_in_order(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        years = [r["year"] for r in results]
        assert years == sorted(years)

    def test_first_tournament_is_1930(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        assert results[0]["year"] == 1930

    def test_last_tournament_is_2022(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        assert results[-1]["year"] == 2022

    def test_most_tournaments_valid(self):
        data = load_all_data()
        results = validate_tournament_integrity(data)
        n_valid = sum(1 for r in results if r["valid"])
        assert n_valid >= 15

    def test_empty_df_has_errors(self):
        results = validate_tournament_integrity({"matches": pd.DataFrame({"tournament_year": [], "stage": []})})
        for r in results:
            assert len(r["errors"]) > 0


class TestComputeRowCounts:
    def test_returns_dataframe(self):
        data = load_all_data()
        counts = compute_row_counts(data)
        assert isinstance(counts, pd.DataFrame)

    def test_has_expected_columns(self):
        data = load_all_data()
        counts = compute_row_counts(data)
        for col in ["table", "row_count", "column_count"]:
            assert col in counts.columns

    def test_matches_count_positive(self):
        data = load_all_data()
        counts = compute_row_counts(data)
        matches_row = counts[counts["table"] == "matches"]
        if not matches_row.empty:
            assert matches_row["row_count"].iloc[0] > 0

    def test_empty_input(self):
        counts = compute_row_counts({})
        assert len(counts) == 0


class TestComputeSummaryStatistics:
    def test_returns_dict(self):
        data = load_all_data()
        stats = compute_summary_statistics(data)
        assert isinstance(stats, dict)

    def test_has_expected_keys(self):
        data = load_all_data()
        stats = compute_summary_statistics(data)
        for key in ["total_matches", "total_tournaments",
                     "total_goals_scored", "avg_goals_per_match"]:
            assert key in stats, f"Missing: {key}"

    def test_total_matches_positive(self):
        data = load_all_data()
        stats = compute_summary_statistics(data)
        assert stats["total_matches"] > 0

    def test_total_tournaments_is_22(self):
        data = load_all_data()
        stats = compute_summary_statistics(data)
        assert stats["total_tournaments"] == 22

    def test_avg_goals_reasonable(self):
        data = load_all_data()
        stats = compute_summary_statistics(data)
        assert 1.5 <= stats["avg_goals_per_match"] <= 4.0


class TestGenerateValidationReport:
    def test_returns_dict(self):
        report = generate_validation_report()
        assert isinstance(report, dict)

    def test_has_expected_sections(self):
        report = generate_validation_report()
        for key in ("report_time", "tournament_integrity", "row_counts",
                     "summary_statistics", "summary"):
            assert key in report, f"Missing: {key}"

    def test_tournament_integrity_has_details(self):
        report = generate_validation_report()
        ti = report["tournament_integrity"]
        assert isinstance(ti, dict)
        assert "details" in ti
        assert len(ti["details"]) == 22

    def test_row_counts_is_list(self):
        report = generate_validation_report()
        assert isinstance(report["row_counts"], list)
        assert len(report["row_counts"]) > 0

    def test_summary_has_metrics(self):
        report = generate_validation_report()
        s = report["summary_statistics"]
        assert s["total_matches"] > 0
        assert s["total_tournaments"] == 22
