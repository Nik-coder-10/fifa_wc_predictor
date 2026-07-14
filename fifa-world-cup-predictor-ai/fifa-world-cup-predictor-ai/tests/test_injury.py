"""
Tests for injury risk model pipeline.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import pandas as pd
import numpy as np
import pytest

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "worldcup")


@pytest.fixture(scope="module")
def injury_events():
    from worldcup.injury import generate_injury_events
    return generate_injury_events()


@pytest.fixture(scope="module")
def injury_features(injury_events):
    from worldcup.injury import engineer_injury_features
    return engineer_injury_features(rebuild_events=False)


@pytest.fixture(scope="module")
def injury_models(injury_features):
    from worldcup.injury import train_injury_models
    return train_injury_models(injury_features)


@pytest.fixture(scope="module")
def backtest_results():
    from worldcup.injury import backtest_injury_model
    return backtest_injury_model()


class TestGenerateInjuryEvents:
    def test_returns_dataframe(self, injury_events):
        assert isinstance(injury_events, pd.DataFrame)

    def test_has_expected_columns(self, injury_events):
        if not injury_events.empty:
            expected = {"player_id", "tournament_year", "match_id", "injury_type",
                        "severity", "recovery_days", "is_muscle_injury",
                        "nation", "jersey", "position"}
            assert expected.issubset(injury_events.columns)

    def test_non_empty(self, injury_events):
        assert len(injury_events) > 0

    def test_injury_types_valid(self, injury_events):
        if not injury_events.empty:
            valid = {"muscle", "hamstring", "ligament", "concussion", "fracture", "ankle_sprain"}
            assert injury_events["injury_type"].isin(valid).all()

    def test_recovery_days_positive(self, injury_events):
        if not injury_events.empty:
            assert (injury_events["recovery_days"] > 0).all()

    def test_recovery_complete_is_binary(self, injury_events):
        if not injury_events.empty:
            assert injury_events["recovery_complete_before_end"].isin({0, 1}).all()


class TestEngineerInjuryFeatures:
    def test_returns_dataframe(self, injury_features):
        assert isinstance(injury_features, pd.DataFrame)

    def test_has_expected_columns(self, injury_features):
        if not injury_features.empty:
            expected = {"player_id", "tournament_year", "age", "minutes_played",
                        "previous_injuries", "previous_muscle_injuries",
                        "avg_recovery_days", "days_since_last_injury",
                        "availability_probability", "reinjury_risk",
                        "fixture_congestion"}
            assert expected.issubset(injury_features.columns)

    def test_non_empty(self, injury_features):
        assert len(injury_features) > 0

    def test_availability_in_range(self, injury_features):
        if not injury_features.empty:
            assert injury_features["availability_probability"].between(0, 1).all()

    def test_reinjury_risk_binary(self, injury_features):
        if not injury_features.empty:
            assert injury_features["reinjury_risk"].isin({0, 1}).all()

    def test_no_null_values(self, injury_features):
        if not injury_features.empty:
            assert injury_features.isna().sum().sum() == 0

    def test_previous_injuries_non_negative(self, injury_features):
        if not injury_features.empty:
            assert (injury_features["previous_injuries"] >= 0).all()

    def test_fixture_congestion_positive(self, injury_features):
        if not injury_features.empty:
            assert (injury_features["fixture_congestion"] > 0).all()


class TestTrainInjuryModels:
    def test_returns_dict(self, injury_models):
        assert isinstance(injury_models, dict)

    def test_has_both_models(self, injury_models):
        assert "availability" in injury_models
        assert "reinjury" in injury_models

    def test_availability_has_metrics(self, injury_models):
        metrics = injury_models["availability"]["metrics"]
        for key in ("rmse", "mae", "r2"):
            assert key in metrics

    def test_reinjury_has_metrics(self, injury_models):
        metrics = injury_models["reinjury"]["metrics"]
        for key in ("accuracy", "precision", "recall", "f1"):
            assert key in metrics

    def test_feature_importance_sorted(self, injury_models):
        fi = injury_models["reinjury"]["feature_importance"]
        scores = [f["importance"] for f in fi]
        assert scores == sorted(scores, reverse=True)


class TestBacktest:
    def test_returns_dict(self, backtest_results):
        assert isinstance(backtest_results, dict)

    def test_has_summary(self, backtest_results):
        assert "summary" in backtest_results
        assert "folds" in backtest_results

    def test_has_multiple_folds(self, backtest_results):
        assert backtest_results["summary"]["n_folds"] >= 5

    def test_summary_has_metrics(self, backtest_results):
        s = backtest_results["summary"]
        assert "avg_rmse" in s["availability"]
        assert "avg_f1" in s["reinjury"]


class TestVerify:
    def test_passes_all_checks(self):
        from worldcup.injury import verify_calculations
        checks = verify_calculations()
        assert len(checks["failed"]) == 0

    def test_reports_passed_count(self):
        from worldcup.injury import verify_calculations
        checks = verify_calculations()
        assert len(checks["passed"]) >= 5
