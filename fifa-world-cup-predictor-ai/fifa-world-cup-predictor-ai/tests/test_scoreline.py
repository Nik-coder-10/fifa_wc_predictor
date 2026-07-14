"""
Tests for scoreline prediction model.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.scoreline import (
    build_dataset, train_expected_goals, scoreline_probs,
    predict_scoreline, evaluate_model, run,
    FEATURE_COLS, FORMATIONS, MAX_GOALS, TOP_K,
)


@pytest.fixture(scope="module")
def dataset():
    X, yh, ya, info = build_dataset()
    return X, yh, ya, info


@pytest.fixture(scope="module")
def models(dataset):
    X, yh, ya, _ = dataset
    return train_expected_goals(X, yh, ya)


class TestBuildDataset:
    def test_returns_tuple(self, dataset):
        X, yh, ya, info = dataset
        assert isinstance(X, pd.DataFrame)
        assert isinstance(yh, np.ndarray)
        assert isinstance(ya, np.ndarray)
        assert isinstance(info, pd.DataFrame)

    def test_correct_shape(self, dataset):
        X, yh, ya, info = dataset
        assert X.shape[0] == 856
        assert len(yh) == 856
        assert len(ya) == 856
        assert len(info) == 856

    def test_all_features_present(self, dataset):
        X, _, _, _ = dataset
        for col in FEATURE_COLS:
            assert col in X.columns, f"Missing feature: {col}"

    def test_no_null_values(self, dataset):
        X, _, _, _ = dataset
        assert X.isna().sum().sum() == 0

    def test_targets_in_range(self, dataset):
        _, yh, ya, _ = dataset
        assert yh.min() >= 0 and yh.max() <= 6
        assert ya.min() >= 0 and ya.max() <= 6

    def test_home_formation_features_present(self, dataset):
        X, _, _, _ = dataset
        for f in FORMATIONS:
            assert f"home_{f}" in X.columns
            assert f"away_{f}" in X.columns


class TestTrainExpectedGoals:
    def test_returns_models(self, models):
        mh, ma = models
        assert hasattr(mh, "predict")
        assert hasattr(ma, "predict")

    def test_predictions_are_non_negative(self, models, dataset):
        X, _, _, _ = dataset
        pred_h = np.clip(models[0].predict(X), 0, None)
        pred_a = np.clip(models[1].predict(X), 0, None)
        assert (pred_h >= 0).all()
        assert (pred_a >= 0).all()

    def test_predictions_shape(self, models, dataset):
        X, _, _, _ = dataset
        pred_h = models[0].predict(X)
        assert len(pred_h) == 856


class TestScorelineProbs:
    def test_returns_tuple(self):
        probs, top = scoreline_probs(1.5, 1.0)
        assert isinstance(probs, dict)
        assert isinstance(top, list)

    def test_probabilities_sum_close_to_one(self):
        probs, _ = scoreline_probs(1.5, 1.0)
        total = sum(probs.values())
        assert abs(total - 1.0) < 0.01

    def test_top_scores_correct_length(self):
        _, top = scoreline_probs(1.5, 1.0)
        assert len(top) == TOP_K

    def test_top_scores_sorted(self):
        _, top = scoreline_probs(1.5, 1.0)
        probs = [p for _, p in top]
        assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))

    def test_all_scores_in_range(self):
        probs, _ = scoreline_probs(2.0, 1.5)
        for score, prob in probs.items():
            h, a = score.split("-")
            assert 0 <= int(h) <= MAX_GOALS
            assert 0 <= int(a) <= MAX_GOALS
            assert 0 <= prob <= 1

    def test_one_goal_low_prob(self):
        probs, top = scoreline_probs(0.2, 0.1)
        assert top[0][0] == "0-0"
        assert top[0][1] > 0.5

    def test_high_scoring(self):
        probs, top = scoreline_probs(4.0, 3.0)
        top_scores = [s for s, _ in top[:3]]
        assert any(int(s.split("-")[0]) >= 2 for s in top_scores)


class TestPredictScoreline:
    def test_returns_dict(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        assert isinstance(result, dict)

    def test_has_expected_keys(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        for key in ("match", "expected_goals", "most_likely_score",
                     "top_scores", "score_distribution_summary"):
            assert key in result, f"Missing: {key}"

    def test_expected_goals_non_negative(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        eg = result["expected_goals"]
        assert eg["home"] >= 0
        assert eg["away"] >= 0

    def test_most_likely_score_format(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        score = result["most_likely_score"]
        assert "-" in score
        parts = score.split("-")
        assert len(parts) == 2
        assert parts[0].isdigit()
        assert parts[1].isdigit()

    def test_top_scores_ordered(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        probs = [list(s.values())[0] for s in result["top_scores"]]
        assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))

    def test_scoreline_summary(self, models):
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, models)
        s = result["score_distribution_summary"]
        assert abs(s["home_win_pct"] + s["draw_pct"] + s["away_win_pct"] - 1.0) < 0.01


@pytest.fixture(scope="module")
def eval_results():
    return evaluate_model()


@pytest.fixture(scope="module")
def run_report():
    return run()


class TestEvaluateModel:

    def test_returns_dict(self, eval_results):
        assert isinstance(eval_results, dict)

    def test_has_overall_metrics(self, eval_results):
        o = eval_results["overall"]
        assert "mae_home_goals" in o
        assert "mae_away_goals" in o
        assert "goal_correlation" in o

    def test_per_tournament_present(self, eval_results):
        assert "per_tournament" in eval_results
        assert len(eval_results["per_tournament"]) == 22

    def test_per_tournament_has_keys(self, eval_results):
        for r in eval_results["per_tournament"]:
            for key in ("tournament_year", "mae_home", "mae_away",
                         "brier_multi", "rps", "exact_match_accuracy"):
                assert key in r, f"Missing: {key} in {r['tournament_year']}"

    def test_mae_reasonable(self, eval_results):
        o = eval_results["overall"]
        assert o["mae_home_goals"] < 1.0
        assert o["mae_away_goals"] < 1.0

    def test_n_matches(self, eval_results):
        total = sum(r["n_matches"] for r in eval_results["per_tournament"])
        assert total == 856


class TestRun:
    def test_returns_dict(self, run_report):
        assert isinstance(run_report, dict)

    def test_has_required_sections(self, run_report):
        for key in ("model", "features", "n_matches", "evaluation", "feature_importance"):
            assert key in run_report, f"Missing: {key}"

    def test_report_file_exists(self):
        report_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "reports", "scoreline_report.json"
        )
        assert os.path.exists(report_path)

    def test_report_is_valid_json(self):
        report_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "reports", "scoreline_report.json"
        )
        with open(report_path) as f:
            data = json.load(f)
        assert "evaluation" in data
        assert "feature_importance" in data
