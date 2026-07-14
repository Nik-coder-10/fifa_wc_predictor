"""
Tests for ensemble prediction model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.ensemble import (
    load_match_data, prepare_features,
    train_xgboost, train_lightgbm, train_neural_network,
    train_single_ensemble, predict_ensemble,
    compute_metrics, ci_coverage,
    backtest, predict_match, save_backtest,
    FEATURE_COLS, CLASS_NAMES,
)


@pytest.fixture(scope="module")
def match_data():
    return load_match_data()


@pytest.fixture(scope="module")
def X_y(match_data):
    return prepare_features(match_data)


@pytest.fixture(scope="module")
def ensemble(match_data):
    X, y = prepare_features(match_data)
    return train_single_ensemble(X, y)


@pytest.fixture(scope="module")
def backtest_results():
    return backtest()


class TestLoadMatchData:
    def test_returns_dataframe(self, match_data):
        assert isinstance(match_data, pd.DataFrame)

    def test_has_expected_columns(self, match_data):
        expected = {"match_id", "tournament_year", "stage",
                     "home_strength", "away_strength", "strength_diff",
                     "home_win", "draw", "away_win"}
        assert expected.issubset(match_data.columns)

    def test_non_empty(self, match_data):
        assert len(match_data) > 0

    def test_all_tournaments_present(self, match_data):
        years = sorted(match_data["tournament_year"].unique())
        assert 1930 in years and 2022 in years

    def test_no_null_targets(self, match_data):
        assert match_data[["home_win", "draw", "away_win"]].isna().sum().sum() == 0


class TestPrepareFeatures:
    def test_returns_tuple(self, X_y):
        X, y = X_y
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, np.ndarray)

    def test_has_all_feature_columns(self, X_y):
        X, _ = X_y
        for col in FEATURE_COLS:
            assert col in X.columns, f"Missing: {col}"

    def test_target_is_multiclass(self, X_y):
        _, y = X_y
        assert set(y) == {0, 1, 2}

    def test_no_null_features(self, X_y):
        X, _ = X_y
        assert X.isna().sum().sum() == 0

    def test_year_norm_in_range(self, X_y):
        X, _ = X_y
        assert X["year_norm"].between(0, 1).all()


class TestTrainModels:
    def test_xgboost_returns_model(self, X_y):
        X, y = X_y
        model = train_xgboost(X, y)
        assert hasattr(model, "predict_proba")

    def test_lightgbm_returns_model(self, X_y):
        X, y = X_y
        model = train_lightgbm(X, y)
        assert hasattr(model, "predict_proba")

    def test_neural_network_returns_tuple(self, X_y):
        X, y = X_y
        model, scaler = train_neural_network(X, y)
        assert hasattr(model, "predict_proba")
        assert hasattr(scaler, "transform")

    def test_single_ensemble_returns_dict(self, X_y):
        X, y = X_y
        models = train_single_ensemble(X, y)
        for key in ("xgb", "lgb", "nn", "scaler"):
            assert key in models


class TestPredictEnsemble:
    def test_returns_dict_with_expected_keys(self, ensemble, X_y):
        X, _ = X_y
        preds = predict_ensemble(ensemble, X.iloc[:10])
        assert set(preds.keys()) == {"mean_probs", "std_probs", "ci_lower",
                                       "ci_upper", "xgb_probs", "lgb_probs",
                                       "nn_probs"}

    def test_mean_probs_sum_to_one(self, ensemble, X_y):
        X, _ = X_y
        preds = predict_ensemble(ensemble, X.iloc[:10])
        sums = preds["mean_probs"].sum(axis=1)
        assert np.allclose(sums, 1.0)

    def test_ci_lower_leq_upper(self, ensemble, X_y):
        X, _ = X_y
        preds = predict_ensemble(ensemble, X.iloc[:10])
        assert (preds["ci_lower"] <= preds["ci_upper"] + 1e-10).all()

    def test_probs_in_range(self, ensemble, X_y):
        X, _ = X_y
        preds = predict_ensemble(ensemble, X.iloc[:10])
        for key in ("mean_probs", "ci_lower", "ci_upper"):
            assert preds[key].min() >= 0
            assert preds[key].max() <= 1


class TestComputeMetrics:
    def test_returns_dict(self):
        y_true = np.array([0, 1, 2, 0, 1])
        probs = np.array([[0.6, 0.2, 0.2],
                          [0.2, 0.6, 0.2],
                          [0.2, 0.2, 0.6],
                          [0.7, 0.1, 0.2],
                          [0.1, 0.7, 0.2]])
        metrics = compute_metrics(y_true, probs)
        assert set(metrics.keys()) == {"accuracy", "log_loss", "brier_score", "roc_auc", "raw_accuracy"}

    def test_accuracy_perfect(self):
        y_true = np.array([0, 1, 2])
        probs = np.eye(3)
        metrics = compute_metrics(y_true, probs)
        assert metrics["accuracy"] == 1.0

    def test_handles_missing_class(self):
        y_true = np.array([0, 0, 2, 2])
        probs = np.array([[0.6, 0.2, 0.2],
                          [0.7, 0.1, 0.2],
                          [0.2, 0.2, 0.6],
                          [0.1, 0.3, 0.6]])
        metrics = compute_metrics(y_true, probs)
        assert metrics["accuracy"] > 0
        assert metrics["log_loss"] > 0


class TestCICoverage:
    def test_returns_float(self):
        y_true = np.array([0, 1, 0])
        ci_lower = np.array([[0.3, 0.2, 0.1],
                             [0.2, 0.3, 0.1],
                             [0.3, 0.2, 0.1]])
        ci_upper = np.array([[0.7, 0.6, 0.5],
                             [0.6, 0.7, 0.5],
                             [0.7, 0.6, 0.5]])
        cov = ci_coverage(y_true, ci_lower, ci_upper)
        assert isinstance(cov, float)

    def test_all_covered_when_ci_wide(self):
        y_true = np.array([0, 1, 2])
        ci_lower = np.zeros((3, 3))
        ci_upper = np.ones((3, 3))
        assert ci_coverage(y_true, ci_lower, ci_upper) == 1.0


class TestBacktest:
    def test_returns_dict(self, backtest_results):
        assert isinstance(backtest_results, dict)

    def test_has_expected_keys(self, backtest_results):
        assert set(backtest_results.keys()) == {"per_tournament", "overall",
                                                  "model_comparison", "n_tournaments"}

    def test_has_22_tournaments(self, backtest_results):
        assert backtest_results["n_tournaments"] == 22

    def test_overall_has_metrics(self, backtest_results):
        for key in ("accuracy", "log_loss", "brier_score", "roc_auc"):
            assert key in backtest_results["overall"]

    def test_overall_accuracy_better_than_random(self, backtest_results):
        assert backtest_results["overall"]["accuracy"] > 1/3

    def test_per_tournament_has_all_years(self, backtest_results):
        expected = [1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970,
                    1974, 1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006,
                    2010, 2014, 2018, 2022]
        years = sorted([r["tournament_year"] for r in backtest_results["per_tournament"]])
        assert years == expected

    def test_model_comparison_has_ensemble(self, backtest_results):
        assert "ensemble" in backtest_results["model_comparison"]

    def test_each_tournament_has_model_accuracies(self, backtest_results):
        for r in backtest_results["per_tournament"]:
            for key in ("xgb_accuracy", "lgb_accuracy", "nn_accuracy"):
                assert key in r

    def test_n_matches_per_tournament(self, backtest_results):
        total = sum(r["n_matches"] for r in backtest_results["per_tournament"])
        assert total == 856


class TestPredictMatch:
    def test_returns_dict(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        assert isinstance(result, dict)

    def test_has_expected_keys(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        for key in ("match", "stage", "tournament_year", "prediction", "probabilities"):
            assert key in result, f"Missing: {key}"

    def test_probabilities_has_all_classes(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        for cls in CLASS_NAMES:
            assert cls in result["probabilities"], f"Missing: {cls}"

    def test_probabilities_sum_close_to_one(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        total = sum(v["mean"] for v in result["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_each_prob_has_ci(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        for cls in CLASS_NAMES:
            assert "ci_95_lower" in result["probabilities"][cls]
            assert "ci_95_upper" in result["probabilities"][cls]

    def test_prediction_is_valid_class(self):
        result = predict_match("Brazil", "Argentina", "Final", 2026)
        assert result["prediction"] in CLASS_NAMES

    def test_with_unknown_teams(self):
        result = predict_match("Unknown", "Fictional", "Group Stage", 2026)
        assert result["prediction"] in CLASS_NAMES

    def test_group_stage_vs_knockout(self):
        gs = predict_match("Brazil", "Argentina", "Group Stage", 2026)
        ko = predict_match("Brazil", "Argentina", "Final", 2026)
        assert gs["prediction"] in CLASS_NAMES
        assert ko["prediction"] in CLASS_NAMES


class TestSaveBacktest:
    def test_returns_report(self):
        report = save_backtest()
        assert isinstance(report, dict)
        assert "backtest" in report
        assert "final_ensemble" in report

    def test_report_file_exists(self):
        report_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "reports", "ensemble_backtest.json"
        )
        assert os.path.exists(report_path)

    def test_report_is_valid_json(self):
        import json
        report_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "reports", "ensemble_backtest.json"
        )
        with open(report_path) as f:
            data = json.load(f)
        assert "backtest" in data
        assert "final_ensemble" in data


class TestFeatureImportance:
    def test_final_ensemble_has_feature_importance(self):
        from worldcup.ensemble import train_final_ensemble
        final = train_final_ensemble()
        assert "feature_importance" in final
        assert "xgb" in final["feature_importance"]
        assert "lgb" in final["feature_importance"]

    def test_importance_sorted(self):
        from worldcup.ensemble import train_final_ensemble
        final = train_final_ensemble()
        xgb_imp = list(final["feature_importance"]["xgb"].values())
        lgb_imp = list(final["feature_importance"]["lgb"].values())
        assert all(xgb_imp[i] >= xgb_imp[i+1] for i in range(len(xgb_imp)-1)), "XGB importance not sorted"
        assert all(lgb_imp[i] >= lgb_imp[i+1] for i in range(len(lgb_imp)-1)), "LGB importance not sorted"
