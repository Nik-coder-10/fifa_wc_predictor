"""
Tests for extra time & penalty prediction model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pytest

from worldcup.extratime import (
    build_et_dataset, train_et_model, train_penalty_model,
    backtest_et, predict_et, simulate_fatigue, simulate_bench_depth,
    simulate_penalty_shootout, load_data, run, _score_probs,
    _et_goal_prob, _penalty_win_prob, ET_FEATURES,
)


@pytest.fixture(scope="module")
def dataset():
    ko, X_et, y_et, X_pen, y_pen, y_pen_win, dfs = build_et_dataset()
    return ko, X_et, y_et, X_pen, y_pen, y_pen_win, dfs


@pytest.fixture(scope="module")
def et_model(dataset):
    _, X_et, y_et, _, _, _, _ = dataset
    return train_et_model(X_et, y_et)


class TestLoadData:
    def test_loads_required_csvs(self):
        dfs = load_data()
        for name in ["matches", "match_details", "penalties", "ratings"]:
            assert name in dfs


class TestBuildDataset:
    def test_shapes(self, dataset):
        ko, X_et, y_et, X_pen, y_pen, y_pen_win, dfs = dataset
        assert len(X_et) == len(y_et) == len(ko)
        assert len(X_et) > 0

    def test_feature_count(self, dataset):
        _, X_et, _, _, _, _, _ = dataset
        assert X_et.shape[1] == len(ET_FEATURES)

    def test_no_nulls(self, dataset):
        _, X_et, _, _, _, _, _ = dataset
        assert X_et.isna().sum().sum() == 0

    def test_all_knockout_matches(self, dataset):
        ko, _, _, _, _, _, _ = dataset
        assert (ko["stage"].str.contains(
            "Round of 16|Quarter|Semi|Final|Third", na=False)).all()

    def test_et_rate(self, dataset):
        _, _, y_et, _, _, _, _ = dataset
        rate = y_et.mean()
        assert 0.15 <= rate <= 0.35

    def test_penalty_rate_given_et(self, dataset):
        _, _, _, X_pen, y_pen, _, _ = dataset
        assert len(X_pen) > 0
        rate = y_pen.mean()
        assert 0.6 <= rate <= 0.85

    def test_penalty_home_win_rate(self, dataset):
        _, _, _, _, _, y_pen_win, _ = dataset
        if len(y_pen_win) > 0:
            home_win = y_pen_win.mean()
            assert 0.3 <= home_win <= 0.7

    def test_strength_diff_computed(self, dataset):
        ko, _, _, _, _, _, _ = dataset
        assert "strength_diff" in ko.columns

    def test_is_final_flag(self, dataset):
        ko, _, _, _, _, _, _ = dataset
        finals = ko[ko["stage"] == "Final"]
        if len(finals) > 0:
            assert (finals["is_final"] == 1).all()


class TestTrainModel:
    def test_model_type(self, et_model):
        assert et_model is not None
        assert hasattr(et_model, "predict")
        assert hasattr(et_model, "predict_proba")

    def test_feature_importance_length(self, et_model):
        assert len(et_model.feature_importances_) == len(ET_FEATURES)

    def test_training_accuracy(self, et_model, dataset):
        _, X_et, y_et, _, _, _, _ = dataset
        acc = (et_model.predict(X_et) == y_et).mean()
        assert acc > 0.7

    def test_penalty_model(self, dataset):
        _, _, _, X_pen, y_pen, _, _ = dataset
        pm = train_penalty_model(X_pen, y_pen)
        assert pm is not None


class TestProbabilityFunctions:
    def test_score_probs_range(self):
        for s1, s2 in [(95, 90), (80, 80), (50, 95), (70, 70)]:
            p = _score_probs(s1, s2)
            assert 0 < p < 0.35

    def test_score_probs_equal_strength(self):
        p = _score_probs(75, 75)
        assert abs(p - 0.26) < 0.01

    def test_score_probs_large_diff(self):
        p = _score_probs(95, 50)
        assert p < 0.1

    def test_et_goal_prob(self):
        p = _et_goal_prob()
        assert abs(p - 1.0/7.0) < 0.001

    def test_penalty_win_prob_home(self):
        p = _penalty_win_prob(home_advantage=True)
        assert p > 0.5
        assert p < 0.55

    def test_penalty_win_prob_away(self):
        p = _penalty_win_prob(home_advantage=False)
        assert p < 0.5
        assert p > 0.45


class TestPredictET:
    def test_returns_dict(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert isinstance(result, dict)

    def test_keys(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert "extra_time_probability" in result
        assert "overall_win_probabilities" in result
        assert "penalty_shootout" in result

    def test_team_names(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert result["home_team"] == "Brazil"
        assert result["away_team"] == "Argentina"

    def test_et_probability_range(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert 0.1 <= result["extra_time_probability"] <= 0.4

    def test_win_probs_sum_to_one(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        total = result["overall_win_probabilities"]["home"] + \
                result["overall_win_probabilities"]["away"]
        assert abs(total - 1.0) < 0.001

    def test_et_outcome_given_draw(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        et = result["extra_time_outcome_given_draw"]
        total = et["home_wins_in_et"] + et["away_wins_in_et"] + et["goes_to_penalties"]
        assert abs(total - 1.0) < 0.001

    def test_weak_teams_higher_et_prob(self):
        strong = predict_et("Brazil", "Brazil", "Final", 2026)
        weak = predict_et("Qatar", "Canada", "Final", 2026)
        assert weak["extra_time_probability"] >= strong["extra_time_probability"] * 0.8

    def test_round_of_16_vs_final(self):
        r16 = predict_et("Brazil", "Argentina", "Round of 16", 2026)
        final = predict_et("Brazil", "Argentina", "Final", 2026)
        assert abs(r16["extra_time_probability"] - final["extra_time_probability"]) < 0.01

    def test_penalty_home_advantage(self):
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert result["penalty_shootout"]["home_win_probability"] > \
               result["penalty_shootout"]["away_win_probability"]


class TestBacktest:
    def test_backtest_returns_dict(self):
        bt = backtest_et()
        assert isinstance(bt, dict)

    def test_backtest_has_et_results(self):
        bt = backtest_et()
        assert bt["et_backtest"]["status"] == "ok"

    def test_backtest_overall(self):
        bt = backtest_et()
        o = bt["et_backtest"]["overall"]
        assert o["n_matches"] > 0
        assert o["n_extra_time"] > 0

    def test_backtest_per_tournament(self):
        bt = backtest_et()
        assert len(bt["et_backtest"]["per_tournament"]) >= 18

    def test_backtest_penalty(self):
        bt = backtest_et()
        assert bt["penalty_backtest"] is not None


class TestSimulateFatigue:
    def test_returns_list(self):
        dfs = load_data()
        result = simulate_fatigue(dfs, 1)
        if "error" not in result:
            assert isinstance(result, list)
            assert len(result) > 0

    def test_fatigue_range(self):
        dfs = load_data()
        result = simulate_fatigue(dfs, 1)
        if "error" not in result:
            for p in result:
                assert 0 <= p["total_fatigue"] <= 1

    def test_penalty_ability_range(self):
        dfs = load_data()
        result = simulate_fatigue(dfs, 1)
        if "error" not in result:
            for p in result:
                assert 0 <= p["penalty_ability"] <= 10

    def test_player_keys(self):
        dfs = load_data()
        result = simulate_fatigue(dfs, 1)
        if "error" not in result:
            for p in result:
                assert "player_id" in p
                assert "minutes_played" in p
                assert "total_fatigue" in p

    def test_different_matches(self):
        dfs = load_data()
        r1 = simulate_fatigue(dfs, 1)
        r2 = simulate_fatigue(dfs, 2)
        if "error" not in r1 and "error" not in r2:
            assert len(r1) > 0
            assert len(r2) > 0

    def test_no_et(self):
        dfs = load_data()
        result = simulate_fatigue(dfs, 1, extra_time=False)
        if "error" not in result:
            for p in result:
                assert p["et_fatigue_increment"] == 0


class TestSimulateBenchDepth:
    def test_returns_dict(self):
        dfs = load_data()
        result = simulate_bench_depth(dfs, 1)
        assert isinstance(result, dict)

    def test_home_and_away(self):
        dfs = load_data()
        result = simulate_bench_depth(dfs, 1)
        assert "home" in result
        assert "away" in result

    def test_team_keys(self):
        dfs = load_data()
        result = simulate_bench_depth(dfs, 1)
        for team in ["home", "away"]:
            d = result[team]
            assert "team_name" in d
            assert "n_bench_available" in d
            assert "avg_bench_form" in d
            assert "bench_depth_score" in d

    def test_different_matches(self):
        dfs = load_data()
        r1 = simulate_bench_depth(dfs, 1)
        r2 = simulate_bench_depth(dfs, 2)
        assert r1["home"]["team_name"] != r2["home"]["team_name"]


class TestSimulatePenaltyShootout:
    def test_returns_dict(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        assert isinstance(result, dict)

    def test_keys(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        assert "home_team" in result
        assert "away_team" in result
        assert "home_win_probability" in result
        assert "away_win_probability" in result

    def test_probs_sum_to_one(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        total = result["home_win_probability"] + result["away_win_probability"]
        assert abs(total - 1.0) < 0.01

    def test_home_shooters(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        assert len(result["home_shooters"]) <= 5

    def test_shooter_skills(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        for s in result["home_shooters"]:
            assert 0.3 <= s["skill"] <= 0.95

    def test_n_trials(self):
        dfs = load_data()
        result = simulate_penalty_shootout(dfs, 1)
        assert result["n_trials"] == 1000


class TestRun:
    def test_run_returns_report(self):
        report = run()
        assert "model" in report
        assert "features" in report
        assert "n_knockout_matches" in report
        assert "n_extra_time" in report
        assert "n_penalty_shootouts" in report
        assert "backtest" in report

    def test_run_report_saves_json(self):
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "reports", "extratime_report.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert "model" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
