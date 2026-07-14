"""
Tests for venue engine module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.venue import (
    _get_stadiums, _haversine_km, _load_matches,
    compute_venue_features, compute_venue_influence_score,
    generate_venue_report, verify_calculations,
)


class TestGetStadiums:
    def test_returns_list(self):
        stadiums = _get_stadiums(2022)
        assert isinstance(stadiums, list)

    def test_known_year(self):
        stadiums = _get_stadiums(2014)
        assert len(stadiums) > 0

    def test_early_year(self):
        stadiums = _get_stadiums(1930)
        assert len(stadiums) > 0

    def test_stadium_has_data(self):
        stadiums = _get_stadiums(2022)
        assert len(stadiums) > 0
        if isinstance(stadiums[0], dict):
            assert len(stadiums[0]) > 1


class TestHaversine:
    def test_zero_distance(self):
        d = _haversine_km(0, 0, 0, 0)
        assert abs(d) < 0.001

    def test_positive_distance(self):
        d = _haversine_km(-33.9, 151.2, 40.7, -74.0)
        assert d > 10000

    def test_symmetric(self):
        d1 = _haversine_km(10, 20, 30, 40)
        d2 = _haversine_km(30, 40, 10, 20)
        assert abs(d1 - d2) < 0.01


class TestLoadMatches:
    def test_returns_dataframe(self):
        df = _load_matches()
        assert isinstance(df, pd.DataFrame)

    def test_not_empty(self):
        df = _load_matches()
        assert len(df) > 0


class TestComputeVenueFeatures:
    def test_returns_dataframe(self):
        df = compute_venue_features()
        assert isinstance(df, pd.DataFrame)

    def test_not_empty(self):
        df = compute_venue_features()
        assert len(df) > 0

    def test_has_expected_columns(self):
        df = compute_venue_features()
        for col in ["match_id", "tournament_year", "home_continent_advantage", "temperature"]:
            assert col in df.columns, f"Missing: {col}"

    def test_temperature_range(self):
        df = compute_venue_features()
        if "temperature" in df.columns:
            assert df["temperature"].notna().all()

    def test_no_null_values(self):
        df = compute_venue_features()
        assert df.isna().sum().sum() == 0


class TestComputeVenueInfluence:
    def test_returns_dataframe(self):
        df = compute_venue_features()
        result = compute_venue_influence_score(df)
        assert isinstance(result, pd.DataFrame)

    def test_has_influence_score(self):
        df = compute_venue_features()
        result = compute_venue_influence_score(df)
        assert "venue_influence_score" in result.columns

    def test_empty_input(self):
        result = compute_venue_influence_score(pd.DataFrame({
            "temperature": [], "humidity": [], "travel_fatigue": [],
            "altitude": [], "stadium_size": [], "crowd_capacity": [],
            "home_continent_advantage": [],
        }))
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


class TestVerifyCalculations:
    def test_returns_dict(self):
        df = compute_venue_features()
        result = verify_calculations(df)
        assert isinstance(result, dict)

    def test_has_passed_checks(self):
        df = compute_venue_features()
        result = verify_calculations(df)
        assert "passed" in result
        assert len(result["passed"]) >= 1

    def test_has_failed_checks(self):
        df = compute_venue_features()
        result = verify_calculations(df)
        assert "failed" in result


class TestGenerateVenueReport:
    def test_returns_dict(self):
        df = compute_venue_features()
        report = generate_venue_report(df)
        assert isinstance(report, dict)

    def test_has_basic_keys(self):
        df = compute_venue_features()
        report = generate_venue_report(df)
        for key in ["report_time", "total_matches", "tournaments_covered"]:
            assert key in report, f"Missing: {key}"

    def test_total_matches_positive(self):
        df = compute_venue_features()
        report = generate_venue_report(df)
        assert report["total_matches"] > 0
