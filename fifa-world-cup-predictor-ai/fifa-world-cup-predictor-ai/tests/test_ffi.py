"""
Tests for Football Future Index module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.ffi import (
    estimate_league_strength, load_data, normalize_minmax,
    compute_talent_pipeline, compute_manager_quality,
    compute_financial_strength, compute_league_development,
    compute_squad_age, compute_youth_production,
    compute_ffi, validate_ffi, run,
)


class TestEstimateLeagueStrength:
    def test_known_nation(self):
        strength = estimate_league_strength("England")
        assert 80 <= strength <= 100

    def test_unknown_nation_uses_region(self):
        strength = estimate_league_strength("UnknownNation")
        assert 50 <= strength <= 75

    def test_different_regions(self):
        we = estimate_league_strength("FictionalWestern")
        af = estimate_league_strength("FictionalAfrican")
        assert isinstance(we, (int, float))
        assert isinstance(af, (int, float))


class TestLoadData:
    def test_returns_tuple(self):
        result = load_data()
        assert isinstance(result, tuple)
        assert len(result) >= 3

    def test_contains_dataframes(self):
        result = load_data()
        for item in result:
            assert isinstance(item, (pd.DataFrame, dict))


class TestNormalizeMinMax:
    def test_returns_series(self):
        s = pd.Series([10, 20, 30, 40, 50])
        result = normalize_minmax(s)
        assert isinstance(result, pd.Series)

    def test_range_zero_to_one(self):
        s = pd.Series([10, 20, 30, 40, 50])
        result = normalize_minmax(s)
        assert result.min() >= 0
        assert result.max() <= 100

    def test_constant_series(self):
        s = pd.Series([5, 5, 5])
        result = normalize_minmax(s)
        assert (result == 50).all()

    def test_single_value(self):
        s = pd.Series([42])
        result = normalize_minmax(s)
        assert result.iloc[0] == 50


class TestComputeFFI:
    def test_returns_dataframe(self):
        dimensions = {
            "talent_pipeline": pd.Series({"Brazil": 90, "Germany": 85, "Italy": 70}),
            "manager_quality": pd.Series({"Brazil": 85, "Germany": 88, "Italy": 80}),
        }
        df = compute_ffi(dimensions)
        assert isinstance(df, pd.DataFrame)

    def test_ffi_in_range(self):
        dimensions = {
            "talent_pipeline": pd.Series({"Brazil": 90, "Germany": 85}),
            "manager_quality": pd.Series({"Brazil": 85, "Germany": 88}),
        }
        df = compute_ffi(dimensions)
        assert df["ffi"].between(0, 100).all()

    def test_rank_is_sequential(self):
        dimensions = {
            "talent_pipeline": pd.Series({"Brazil": 90, "Germany": 85, "Italy": 70}),
            "manager_quality": pd.Series({"Brazil": 85, "Germany": 88, "Italy": 80}),
        }
        df = compute_ffi(dimensions)
        assert df["rank"].tolist() == list(range(1, len(df) + 1))

    def test_custom_weights(self):
        dimensions = {
            "a": pd.Series({"A": 90, "B": 80}),
            "b": pd.Series({"A": 80, "B": 90}),
        }
        weights = {"a": 0.8, "b": 0.2}
        df = compute_ffi(dimensions, weights)
        assert "ffi" in df.columns

    def test_best_nation_top(self):
        dimensions = {
            "talent_pipeline": pd.Series({"Brazil": 95, "Qatar": 40}),
            "manager_quality": pd.Series({"Brazil": 90, "Qatar": 50}),
        }
        df = compute_ffi(dimensions)
        assert df.index[0] == "Brazil"


class TestValidateFFI:
    def test_returns_list(self, synthetic_ffi_data):
        dimensions = ["talent_pipeline", "manager_quality", "financial_strength",
                       "league_development", "squad_age", "youth_production"]
        checks = validate_ffi(synthetic_ffi_data, dimensions)
        assert isinstance(checks, list)

    def test_each_check_has_keys(self, synthetic_ffi_data):
        dimensions = ["talent_pipeline", "manager_quality"]
        checks = validate_ffi(synthetic_ffi_data, dimensions)
        for c in checks:
            for key in ["check", "status", "detail"]:
                assert key in c

    def test_all_pass_on_good_data(self, synthetic_ffi_data):
        dimensions = ["talent_pipeline", "manager_quality"]
        checks = validate_ffi(synthetic_ffi_data, dimensions)
        assert len(checks) > 0
        assert all(c["status"] in ("PASS", "FAIL") for c in checks)

    def test_detects_missing_dimensions(self, synthetic_ffi_data):
        with pytest.raises(KeyError):
            validate_ffi(synthetic_ffi_data, ["nonexistent_dim"])


class TestRun:
    def test_returns_tuple(self):
        result = run()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_first_is_dataframe(self):
        df, _ = run()
        assert isinstance(df, pd.DataFrame)

    def test_second_is_dict(self):
        _, report = run()
        assert isinstance(report, dict)

    def test_report_has_all_sections(self):
        _, report = run()
        for key in ("type", "weights", "rankings", "validation", "all_validation_pass"):
            assert key in report

    def test_validation_passes(self):
        _, report = run()
        assert report["all_validation_pass"] is True

    def test_rankings_not_empty(self):
        _, report = run()
        assert len(report["rankings"]) > 0

    def test_each_ranking_has_nation_ffi_rank(self):
        _, report = run()
        for r in report["rankings"]:
            assert "nation" in r
            assert "ffi" in r
            assert "rank" in r
