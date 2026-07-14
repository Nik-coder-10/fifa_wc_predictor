"""
Tests for player feature engineering module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.features import (
    engineer_features, generate_feature_importance_report,
    verify_no_nulls, _derive_birth_year,
)


class TestDeriveBirthYear:
    def test_returns_int(self):
        by = _derive_birth_year(42, "FWD", 2026)
        assert isinstance(by, int)

    def test_reasonable_age(self):
        by = _derive_birth_year(42, "FWD", 2026)
        age = 2026 - by
        assert 18 <= age <= 40

    def test_gk_older(self):
        gk_by = _derive_birth_year(1, "GK", 2026)
        fwd_by = _derive_birth_year(2, "FWD", 2026)
        assert (2026 - gk_by) >= (2026 - fwd_by)

    def test_deterministic(self):
        assert _derive_birth_year(42, "FWD", 2026) == _derive_birth_year(42, "FWD", 2026)

    def test_different_positions(self):
        for pos in ["GK", "DEF", "MID", "FWD"]:
            by = _derive_birth_year(100, pos, 2026)
            assert isinstance(by, int)


class TestEngineerFeatures:
    def test_returns_dataframe(self):
        df = engineer_features()
        assert isinstance(df, pd.DataFrame)

    def test_not_empty(self):
        df = engineer_features()
        assert len(df) > 0

    def test_has_expected_columns(self):
        df = engineer_features()
        expected = {"player_id", "tournament_year", "age", "minutes_played",
                     "goals", "assists", "avg_rating", "position"}
        assert expected.issubset(df.columns)

    def test_no_null_values(self):
        df = engineer_features()
        assert df.isna().sum().sum() == 0

    def test_ratings_in_range(self):
        df = engineer_features()
        assert df["avg_rating"].between(1, 10).all()

    def test_minutes_non_negative(self):
        df = engineer_features()
        assert (df["minutes_played"] >= 0).all()

    def test_goals_non_negative(self):
        df = engineer_features()
        assert (df["goals"] >= 0).all()

    def test_market_value_non_negative(self):
        df = engineer_features()
        if "market_value_eur" in df.columns:
            assert (df["market_value_eur"] >= 0).all()

    def test_many_tournaments(self):
        df = engineer_features()
        n_tournaments = df["tournament_year"].nunique()
        assert n_tournaments >= 10

    def test_valid_positions(self):
        df = engineer_features()
        valid = {"GK", "DEF", "MID", "FWD"}
        assert df["position"].isin(valid).all()

    def test_age_range(self):
        df = engineer_features()
        assert df["age"].between(15, 45).all()


class TestFeatureImportanceReport:
    def test_returns_dict(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        assert isinstance(report, dict)

    def test_has_required_keys(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        for key in ("total_players", "total_rows", "feature_importance",
                     "top_features", "bottom_features"):
            assert key in report, f"Missing {key}"

    def test_feature_importance_list(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        assert len(report["feature_importance"]) > 0

    def test_importance_sorted(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        scores = [f["importance_score"] for f in report["feature_importance"]]
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_top_features_not_empty(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        assert len(report["top_features"]) > 0

    def test_tournaments_covered(self):
        df = engineer_features()
        report = generate_feature_importance_report(df)
        assert len(report.get("tournaments_covered", [])) >= 10


class TestVerifyNoNulls:
    def test_passes_on_good_data(self):
        df = pd.DataFrame({"age": [25, 27], "goals": [3, 5], "assists": [1, 2]})
        result = verify_no_nulls(df)
        assert result["has_nulls"] is False

    def test_fails_on_nulls(self):
        df = pd.DataFrame({"age": [25, None], "goals": [3, 5], "assists": [1, 2]})
        result = verify_no_nulls(df)
        assert result["has_nulls"] is True

    def test_reports_null_count(self):
        df = pd.DataFrame({"age": [25, None, None], "goals": [3, 4, 5], "assists": [1, 2, 3]})
        result = verify_no_nulls(df)
        assert result["total_null_cells"] == 2

    def test_reports_null_columns(self):
        df = pd.DataFrame({"age": [1, None], "goals": [None, None], "assists": [1, 2]})
        result = verify_no_nulls(df)
        assert len(result.get("null_details", [])) >= 1
