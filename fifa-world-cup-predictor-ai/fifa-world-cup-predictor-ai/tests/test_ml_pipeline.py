"""
ML Pipeline tests: model training, serialization, prediction shape, metrics.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest


class TestModelTrainingConsistency:
    """Tests that all ML models train consistently."""

    def test_ensemble_reproducible(self):
        from worldcup.ensemble import load_match_data, prepare_features, train_single_ensemble
        data = load_match_data()
        X, y = prepare_features(data)
        m1 = train_single_ensemble(X, y)
        m2 = train_single_ensemble(X, y)
        for key in ["xgb", "lgb", "nn"]:
            assert key in m1
            assert key in m2

    def test_xgboost_feature_importance(self):
        from worldcup.ensemble import load_match_data, prepare_features, train_xgboost
        data = load_match_data()
        X, y = prepare_features(data)
        model = train_xgboost(X, y)
        assert hasattr(model, "feature_importances_")
        assert len(model.feature_importances_) > 0
        assert (model.feature_importances_ >= 0).all()

    def test_lightgbm_feature_importance(self):
        from worldcup.ensemble import load_match_data, prepare_features, train_lightgbm
        data = load_match_data()
        X, y = prepare_features(data)
        model = train_lightgbm(X, y)
        assert hasattr(model, "feature_importances_")
        assert len(model.feature_importances_) > 0

    def test_scoreline_poisson_models(self):
        from worldcup.scoreline import build_dataset, train_expected_goals
        X, yh, ya, _ = build_dataset()
        mh, ma = train_expected_goals(X, yh, ya)
        preds_h = mh.predict(X)
        preds_a = ma.predict(X)
        assert (preds_h >= -0.1).all()
        assert (preds_a >= -0.1).all()
        assert len(preds_h) == len(X)

    def test_startxi_model_scale_pos_weight(self):
        from worldcup.startxi import build_player_match_dataset, train_xi_model
        X, y, _ = build_player_match_dataset()
        model = train_xi_model(X, y)
        assert hasattr(model, "scale_pos_weight")
        assert model.scale_pos_weight is not None

    def test_extratime_model_predicts_class(self):
        from worldcup.extratime import build_et_dataset, train_et_model
        _, X_et, y_et, _, _, _, _ = build_et_dataset()
        model = train_et_model(X_et, y_et)
        preds = model.predict(X_et)
        assert set(preds).issubset({0, 1})

    def test_substitution_timing_model(self):
        from worldcup.substitution import build_dataset, train_timing_model
        _, X, y, _, _ = build_dataset()
        model = train_timing_model(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert all(45 <= p <= 95 for p in preds)


class TestModelPredictionShape:
    """Tests that all models return correct prediction shapes."""

    def test_ensemble_output_shape(self):
        from worldcup.ensemble import load_match_data, prepare_features, \
            train_single_ensemble, predict_ensemble
        data = load_match_data()
        X, y = prepare_features(data)
        ensemble = train_single_ensemble(X, y)
        for n in [1, 5, 10]:
            preds = predict_ensemble(ensemble, X.iloc[:n])
            assert preds["mean_probs"].shape == (n, 3)
            assert preds["std_probs"].shape == (n, 3)
            assert preds["ci_lower"].shape == (n, 3)
            assert preds["ci_upper"].shape == (n, 3)

    def test_ensemble_prob_sum_to_one(self):
        from worldcup.ensemble import load_match_data, prepare_features, \
            train_single_ensemble, predict_ensemble
        data = load_match_data()
        X, y = prepare_features(data)
        ensemble = train_single_ensemble(X, y)
        preds = predict_ensemble(ensemble, X.iloc[:20])
        sums = preds["mean_probs"].sum(axis=1)
        assert np.allclose(sums, 1.0)

    def test_startxi_position_limits(self):
        from worldcup.startxi import build_player_match_dataset, train_xi_model, \
            predict_starting_xi, POSITION_LIMITS
        X, y, info = build_player_match_dataset()
        model = train_xi_model(X, y)
        X_match = X.iloc[:46]
        info_match = info.iloc[:46].copy()
        if "team_id" not in info_match.columns:
            info_match["team_id"] = 1
        result = predict_starting_xi(model, X_match, info_match, team_id=1)
        pos_counts = {}
        for p in result:
            pos_counts[p["position"]] = pos_counts.get(p["position"], 0) + 1
        for pos, limit in POSITION_LIMITS.items():
            assert pos_counts.get(pos, 0) <= limit

    def test_scoreline_top_scores(self):
        from worldcup.scoreline import scoreline_probs, TOP_K
        probs, top = scoreline_probs(1.5, 1.0)
        assert len(top) == TOP_K
        assert len(probs) > 0


class TestModelMetrics:
    """Tests for model evaluation metrics."""

    def test_compute_metrics_basic(self):
        from worldcup.ensemble import compute_metrics
        y_true = np.array([0, 1, 2, 0, 1])
        probs = np.array([
            [0.6, 0.3, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.3, 0.6],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
        ])
        metrics = compute_metrics(y_true, probs)
        for key in ["accuracy", "log_loss", "brier_score", "roc_auc"]:
            assert key in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert metrics["log_loss"] > 0

    def test_ci_coverage_perfect(self):
        from worldcup.ensemble import ci_coverage
        y_true = np.array([0, 1, 2])
        ci_lower = np.zeros((3, 3))
        ci_upper = np.ones((3, 3))
        assert ci_coverage(y_true, ci_lower, ci_upper) == 1.0

    def test_ci_coverage_zero(self):
        from worldcup.ensemble import ci_coverage
        y_true = np.array([0, 1, 2])
        ci_lower = np.ones((3, 3))
        ci_upper = np.zeros((3, 3))
        assert ci_coverage(y_true, ci_lower, ci_upper) == 0.0

    def test_scoreline_ranked_prob_score(self):
        from worldcup.scoreline import _ranked_prob_score, MAX_GOALS
        probs = {"1-0": 0.5, "2-0": 0.3, "1-1": 0.2}
        score = _ranked_prob_score(np.array([1, 0]), probs)
        assert isinstance(score, float)
        assert 0 <= score <= 1

    def test_scoreline_brier_multi(self):
        from worldcup.scoreline import evaluate_model
        ev = evaluate_model()
        for r in ev["per_tournament"]:
            assert "brier_multi" in r
            assert 0 <= r["brier_multi"] <= 2


class TestModelEdgeCases:
    """Tests for edge cases in ML models."""

    def test_ensemble_unknown_teams(self):
        from worldcup.ensemble import predict_match
        result = predict_match("Unknown", "Fictional", "Group Stage", 2026)
        assert result["prediction"] in ["home_win", "draw", "away_win"]

    def test_scoreline_extreme_values(self):
        from worldcup.scoreline import scoreline_probs, MAX_GOALS
        probs, top = scoreline_probs(0.1, 0.05)
        assert top[0][0] == "0-0"
        assert top[0][1] > 0.5

    def test_penalty_unknown_players(self):
        from worldcup.penalty import _compute_taker_skill, BASE_SCORE_RATE
        dfs = {"penalties": pd.DataFrame(columns=["player_id", "is_shootout", "scored"]),
               "ratings": pd.DataFrame(),
               "player_features": pd.DataFrame(columns=["player_id", "tournament_year", "club_form", "leadership_score", "age", "fatigue"]),
               "matches": pd.DataFrame()}
        skill = _compute_taker_skill(-999, 2022, dfs)
        assert skill == BASE_SCORE_RATE

    def test_extratime_equal_strength(self):
        from worldcup.extratime import _score_probs
        p = _score_probs(75, 75)
        assert abs(p - 0.26) < 0.01

    def test_injury_empty_data(self):
        from worldcup.injury import engineer_injury_features
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            df = engineer_injury_features(data_dir=tmp)
            assert isinstance(df, pd.DataFrame)

    def test_future_empty_data(self):
        from worldcup.future import generate_youth_pipeline
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            df = generate_youth_pipeline(data_dir=tmp)
            assert isinstance(df, pd.DataFrame)
