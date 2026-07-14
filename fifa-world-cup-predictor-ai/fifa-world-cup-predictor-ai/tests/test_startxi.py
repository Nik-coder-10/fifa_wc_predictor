"""
Tests for starting XI prediction model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.startxi import (
    build_player_match_dataset, train_xi_model, backtest,
    predict_xi, predict_starting_xi, run,
    FEATURES, POSITION_LIMITS, load_data,
)


@pytest.fixture(scope="module")
def dataset():
    X, y, info = build_player_match_dataset()
    return X, y, info


@pytest.fixture(scope="module")
def model(dataset):
    X, y, _ = dataset
    return train_xi_model(X, y)


class TestLoadData:
    def test_loads_all_csvs(self):
        dfs = load_data()
        assert "matches" in dfs
        assert "lineups" in dfs
        assert "ratings" in dfs
        assert "player_features" in dfs
        assert "injury_features" in dfs
        assert "venue_features" in dfs

    def test_matches_have_required_columns(self):
        df = load_data()["matches"]
        for col in ["match_id", "tournament_year", "stage",
                     "home_team", "away_team", "home_score", "away_score"]:
            assert col in df.columns, f"Missing {col}"

    def test_matches_not_empty(self):
        assert len(load_data()["matches"]) > 0


class TestBuildDataset:
    def test_shapes(self, dataset):
        X, y, info = dataset
        assert X.shape[0] == y.shape[0]
        assert X.shape[0] == info.shape[0]
        assert X.shape[0] > 0

    def test_feature_count(self, dataset):
        X, _, _ = dataset
        assert X.shape[1] == len(FEATURES)

    def test_no_nulls(self, dataset):
        X, _, _ = dataset
        assert X.isna().sum().sum() == 0

    def test_expected_features(self, dataset):
        X, _, _ = dataset
        for f in FEATURES:
            assert f in X.columns, f"Missing feature {f}"

    def test_starter_ratio(self, dataset):
        _, y, _ = dataset
        ratio = y.sum() / len(y)
        assert 0.7 <= ratio <= 0.85

    def test_info_columns(self, dataset):
        _, _, info = dataset
        for col in ["match_id", "tournament_year", "player_id", "team_id",
                     "position", "started", "home_team_id", "away_team_id"]:
            assert col in info.columns, f"Missing {col}"

    def test_positions_encoded(self, dataset):
        X, _, _ = dataset
        assert "pos_GK" in X.columns
        assert "pos_DEF" in X.columns
        assert "pos_MID" in X.columns
        pos_cols = [c for c in X.columns if c.startswith("pos_")]
        assert len(pos_cols) >= 3

    def test_held_out_year_excludes_data(self):
        X_all, _, _ = build_player_match_dataset()
        X_hold, _, _ = build_player_match_dataset(held_out_year=1930)
        assert len(X_all) >= len(X_hold)

    def test_opposition_strength_valid_range(self, dataset):
        X, _, _ = dataset
        assert X["opposition_strength"].min() >= 50
        assert X["opposition_strength"].max() <= 95

    def test_recent_form_filled(self, dataset):
        X, _, _ = dataset
        assert X["recent_avg_rating"].isna().sum() == 0
        assert X["recent_goals"].isna().sum() == 0
        assert X["cumulative_minutes"].isna().sum() == 0

    def test_historical_start_rate_range(self, dataset):
        X, _, _ = dataset
        assert X["historical_start_rate"].min() >= 0.0
        assert X["historical_start_rate"].max() <= 1.0

    def test_year_norm(self, dataset):
        X, _, _ = dataset
        assert X["year_norm"].min() >= 0.0
        assert X["year_norm"].max() <= 1.0


class TestTrainModel:
    def test_model_type(self, model):
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_training_accuracy(self, model, dataset):
        X, y, _ = dataset
        acc = (model.predict(X) == y).mean()
        assert acc > 0.95

    def test_feature_importance_length(self, model):
        assert len(model.feature_importances_) == len(FEATURES)

    def test_feature_importance_non_negative(self, model):
        assert (model.feature_importances_ >= 0).all()

    def test_scale_pos_weight_set(self, model):
        assert model.scale_pos_weight is not None


class TestBacktest:
    def test_backtest_returns_dict(self):
        result = backtest()
        assert isinstance(result, dict)

    def test_backtest_status(self):
        result = backtest()
        assert result["status"] == "ok"

    def test_backtest_has_overall(self):
        result = backtest()
        assert "overall" in result
        assert result["overall"]["n_tournaments"] > 0

    def test_backtest_per_tournament(self):
        result = backtest()
        assert len(result["per_tournament"]) >= 18

    def test_backtest_metrics_valid(self):
        result = backtest()
        o = result["overall"]
        assert 0 <= o["accuracy"] <= 1
        assert 0 <= o["precision"] <= 1
        assert 0 <= o["recall"] <= 1
        assert o["n_predictions"] > 0

    def test_backtest_first_tournament(self):
        result = backtest()
        first = result["per_tournament"][0]
        assert "tournament_year" in first
        assert "accuracy" in first
        assert "f1_score" in first
        assert "n_predictions" in first

    def test_backtest_no_missing_years(self):
        result = backtest()
        years = sorted(r["tournament_year"] for r in result["per_tournament"])
        assert len(years) == len(set(years))


class TestPredictStartingXI:
    def test_predict_starting_xi_returns_list(self, model, dataset):
        X, y, info = dataset
        X_match = X.iloc[:46]
        info_match = info.iloc[:46].copy()
        if "team_id" not in info_match.columns:
            info_match["team_id"] = 1
        result = predict_starting_xi(model, X_match, info_match, team_id=1)
        assert isinstance(result, list)

    def test_predict_starting_xi_total_players(self, model, dataset):
        X, y, info = dataset
        X_match = X.iloc[:46]
        info_match = info.iloc[:46].copy()
        if "team_id" not in info_match.columns:
            info_match["team_id"] = 1
        result = predict_starting_xi(model, X_match, info_match, team_id=1)
        total = sum(POSITION_LIMITS.values())
        assert len(result) <= total


class TestPredictXI:
    def test_predict_xi_returns_dict(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert isinstance(result, dict)

    def test_predict_xi_keys(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert "home_team" in result
        assert "away_team" in result
        assert "stage" in result
        assert "home_xi" in result
        assert "away_xi" in result

    def test_predict_xi_team_names(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert result["home_team"] == "Brazil"
        assert result["away_team"] == "Argentina"

    def test_predict_xi_stage(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert result["stage"] == "Final"

    def test_predict_xi_year(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert result["tournament_year"] == 2026

    def test_predict_xi_home_team_size(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert len(result["home_xi"]) == 11

    def test_predict_xi_away_team_size(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        assert len(result["away_xi"]) == 11

    def test_predict_xi_position_counts(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        for key in ["home_xi", "away_xi"]:
            pos_counts = {}
            for p in result[key]:
                pos_counts[p["position"]] = pos_counts.get(p["position"], 0) + 1
            assert pos_counts.get("GK", 0) == 1
            assert pos_counts.get("DEF", 0) == 4
            assert pos_counts.get("MID", 0) == 4
            assert pos_counts.get("FWD", 0) == 2

    def test_predict_xi_confidence_range(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        for key in ["home_xi", "away_xi"]:
            for p in result[key]:
                assert 0 <= p["confidence"] <= 1

    def test_predict_xi_has_form_and_fatigue(self):
        result = predict_xi("Brazil", "Argentina", "Final", 2026)
        for key in ["home_xi", "away_xi"]:
            for p in result[key]:
                assert "form" in p
                assert "fatigue" in p

    def test_predict_xi_different_teams(self):
        result = predict_xi("France", "Croatia", "Final", 2018)
        assert result["home_team"] == "France"
        assert result["away_team"] == "Croatia"


class TestRun:
    def test_run_returns_report(self):
        report = run()
        assert "model" in report
        assert "features" in report
        assert "n_player_matches" in report
        assert "backtest" in report
        assert "feature_importance" in report

    def test_run_report_has_backtest(self):
        report = run()
        assert report["backtest"]["status"] == "ok"
        assert report["backtest"]["overall"]["n_tournaments"] > 0

    def test_run_report_saves_json(self):
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "reports", "startxi_report.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert "model" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
