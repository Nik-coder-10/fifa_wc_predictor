"""
Tests for substitution prediction model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.substitution import (
    build_dataset, train_timing_model, backtest,
    predict_subs, assign_tactical_reason, load_data, run,
    TIMING_FEATURES,
)


@pytest.fixture(scope="module")
def dataset():
    df, X, y, patterns, dfs = build_dataset()
    return df, X, y, patterns, dfs


@pytest.fixture(scope="module")
def timing_model(dataset):
    _, X, y, _, _ = dataset
    return train_timing_model(X, y)


class TestLoadData:
    def test_loads_required_csvs(self):
        dfs = load_data()
        for name in ["matches", "substitutions", "lineups", "ratings",
                      "player_features", "cards"]:
            assert name in dfs, f"Missing {name}"

    def test_subs_not_empty(self):
        dfs = load_data()
        assert len(dfs["substitutions"]) > 0

    def test_sub_columns(self):
        dfs = load_data()
        for col in ["match_id", "team", "player_off_id", "player_on_id", "minute"]:
            assert col in dfs["substitutions"].columns, f"Missing {col}"


class TestBuildDataset:
    def test_shapes(self, dataset):
        df, X, y, patterns, dfs = dataset
        assert len(df) == len(X) == len(y)
        assert len(df) > 0

    def test_feature_count(self, dataset):
        _, X, _, _, _ = dataset
        assert X.shape[1] == len(TIMING_FEATURES)

    def test_no_nulls(self, dataset):
        _, X, _, _, _ = dataset
        assert X.isna().sum().sum() == 0

    def test_expected_features(self, dataset):
        _, X, _, _, _ = dataset
        for f in TIMING_FEATURES:
            assert f in X.columns, f"Missing {f}"

    def test_timing_range(self, dataset):
        _, _, y, _, _ = dataset
        assert y.min() >= 55
        assert y.max() <= 85
        assert 65 <= y.mean() <= 75

    def test_tactical_reason_assigned(self, dataset):
        df, _, _, _, _ = dataset
        assert "tactical_reason" in df.columns
        assert df["tactical_reason"].isna().sum() == 0

    def test_position_columns(self, dataset):
        df, _, _, _, _ = dataset
        assert "off_position" in df.columns
        assert "on_position" in df.columns

    def test_sub_number(self, dataset):
        df, _, _, _, _ = dataset
        assert df["sub_number"].min() >= 1
        assert df["sub_number"].max() <= 3

    def test_score_diff(self, dataset):
        df, _, _, _, _ = dataset
        assert "score_diff" in df.columns

    def test_home_away_balance(self, dataset):
        df, _, _, _, _ = dataset
        n_home = (df["sub_team_is_home"] == 1).sum()
        n_away = (df["sub_team_is_home"] == 0).sum()
        assert abs(n_home - n_away) < 0.05 * len(df)

    def test_player_off_fatigue(self, dataset):
        df, _, _, _, _ = dataset
        assert df["player_off_fatigue"].min() >= 0
        assert df["player_off_fatigue"].max() <= 1

    def test_match_importance(self, dataset):
        df, _, _, _, _ = dataset
        assert df["match_importance"].min() >= 0.5
        assert df["match_importance"].max() <= 1.0

    def test_year_norm(self, dataset):
        df, _, _, _, _ = dataset
        assert df["year_norm"].min() >= 0.0
        assert df["year_norm"].max() <= 1.0

    def test_has_patterns(self, dataset):
        _, _, _, patterns, _ = dataset
        assert len(patterns) > 0
        for col in ["sub_number", "off_position", "on_position", "count"]:
            assert col in patterns.columns

    def test_three_subs_per_team_per_match(self, dataset):
        df, _, _, _, _ = dataset
        counts = df.groupby(["match_id", "team"]).size()
        assert (counts == 3).all()


class TestAssignReason:
    def test_attacking(self):
        r = assign_tactical_reason({"score_diff": -1, "on_position": "FWD", "minute": 70})
        assert r == "attacking_shift"

    def test_defensive(self):
        r = assign_tactical_reason({"score_diff": 2, "on_position": "DEF", "minute": 70})
        assert r == "defensive_consolidation"

    def test_disciplinary(self):
        r = assign_tactical_reason({"player_off_has_card": 1, "minute": 70})
        assert r == "disciplinary_protection"

    def test_fresh_legs(self):
        r = assign_tactical_reason({"minute": 80, "player_off_fatigue": 0.8})
        assert r == "fresh_legs"

    def test_like_for_like(self):
        r = assign_tactical_reason({"off_position": "MID", "on_position": "MID", "minute": 70})
        assert r == "like_for_like"

    def test_injury_precaution(self):
        r = assign_tactical_reason({"minute": 60})
        assert r == "injury_precaution"

    def test_tactical_rest_fallback(self):
        r = assign_tactical_reason({"minute": 70, "score_diff": 0, "on_position": "GK",
                                     "off_position": "MID", "player_off_fatigue": 0.5})
        assert r == "tactical_rest"

    def test_priority_order(self):
        r = assign_tactical_reason({"player_off_has_card": 1, "score_diff": -1,
                                     "on_position": "FWD", "minute": 60})
        assert r == "disciplinary_protection"


class TestTrainModel:
    def test_model_type(self, timing_model):
        assert hasattr(timing_model, "predict")
        assert hasattr(timing_model, "feature_importances_")

    def test_feature_importance_length(self, timing_model):
        assert len(timing_model.feature_importances_) == len(TIMING_FEATURES)

    def test_feature_importance_non_negative(self, timing_model):
        assert (timing_model.feature_importances_ >= 0).all()

    def test_training_mae(self, timing_model, dataset):
        _, X, y, _, _ = dataset
        preds = timing_model.predict(X)
        mae = float(np.abs(preds - y).mean())
        assert mae < 9.0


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
        assert o["mae_minutes"] > 0
        assert o["rmse_minutes"] > 0
        assert 5000 <= o["n_subs"] <= 5200

    def test_backtest_first_tournament(self):
        result = backtest()
        first = result["per_tournament"][0]
        assert "tournament_year" in first
        assert "mae_minutes" in first
        assert "n_subs" in first

    def test_backtest_no_missing_years(self):
        result = backtest()
        years = [r["tournament_year"] for r in result["per_tournament"]]
        assert len(years) == len(set(years))

    def test_backtest_improves_over_baseline(self):
        result = backtest()
        assert result["overall"]["mae_minutes"] < 9.0


class TestPredictSubs:
    def test_predict_subs_returns_dict(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        assert isinstance(result, dict)

    def test_predict_subs_keys(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        assert "match_id" in result
        assert "match" in result
        assert "stage" in result
        assert "predictions" in result

    def test_predict_subs_has_6_subs(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        assert len(result["predictions"]) == 6

    def test_predict_subs_timing_range(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        for p in result["predictions"]:
            assert 50 <= p["predicted_minute"] <= 90

    def test_predict_subs_reason_assigned(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        for p in result["predictions"]:
            assert isinstance(p["predicted_tactical_reason"], str)

    def test_predict_subs_player_keys(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        for p in result["predictions"]:
            assert "player_off" in p
            assert "player_on" in p
            assert "id" in p["player_off"]
            assert "name" in p["player_off"]
            assert "position" in p["player_off"]

    def test_predict_subs_bench_info(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        result = predict_subs(1, timing_model, dfs)
        for p in result["predictions"]:
            assert "bench_available" in p
            assert len(p["bench_available"]) > 0

    def test_predict_subs_different_matches(self, timing_model, dataset):
        _, _, _, _, dfs = dataset
        r1 = predict_subs(1, timing_model, dfs)
        r2 = predict_subs(2, timing_model, dfs)
        assert r1["match_id"] != r2["match_id"]
        assert r1["match"] != r2["match"]


class TestRun:
    def test_run_returns_report(self):
        report = run()
        assert "model" in report
        assert "timing_features" in report
        assert "n_subs" in report
        assert "timing_backtest" in report
        assert "feature_importance_timing" in report
        assert "tactical_reason_distribution" in report

    def test_run_report_saves_json(self):
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "reports", "substitution_report.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert "model" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
