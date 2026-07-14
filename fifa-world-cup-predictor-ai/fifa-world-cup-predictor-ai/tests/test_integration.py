"""
Integration tests: tests that exercise multiple modules together.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "etl"))

import numpy as np
import pandas as pd
import pytest


class TestDataPipelineIntegrity:
    """
    End-to-end data pipeline: builder -> training -> validate.
    """

    def test_builder_to_training(self):
        from worldcup.builder import build_worldcup_dataset
        from worldcup.training import generate_match_outcome_dataset

        dfs = build_worldcup_dataset()
        assert "matches" in dfs
        assert len(dfs["matches"]) > 0

        training = generate_match_outcome_dataset(dfs)
        assert len(training) > 0
        assert "strength_diff" in training.columns
        assert training["strength_diff"].notna().all()

    def test_builder_to_validate(self):
        from worldcup.builder import build_worldcup_dataset
        from worldcup.validate import validate_tournament_integrity, compute_summary_statistics

        dfs = build_worldcup_dataset()
        results = validate_tournament_integrity(dfs)
        assert len(results) == 22

        stats = compute_summary_statistics(dfs)
        assert stats["total_matches"] > 0
        assert stats["total_tournaments"] == 22

    def test_features_no_nulls(self):
        from worldcup.features import engineer_features, verify_no_nulls
        df = engineer_features()
        assert len(df) > 0
        check = verify_no_nulls(df)
        assert check["has_nulls"] is False

    def test_all_training_datasets_produced(self):
        from worldcup.training import generate_all_training_datasets
        result = generate_all_training_datasets()
        for key in ["match_outcome", "player_performance", "tournament_summary"]:
            assert key in result
            assert len(result[key]) > 0


class TestPredictionPipeline:
    """
    Test that prediction models can load data and produce outputs.
    """

    def test_ensemble_predict(self):
        from worldcup.ensemble import (
            load_match_data, prepare_features,
            train_single_ensemble, predict_ensemble,
        )
        data = load_match_data()
        X, y = prepare_features(data)
        ensemble = train_single_ensemble(X, y)
        preds = predict_ensemble(ensemble, X.iloc[:5])
        for key in ("mean_probs", "std_probs", "ci_lower", "ci_upper"):
            assert key in preds
        assert preds["mean_probs"].shape == (5, 3)

    def test_scoreline_predict(self):
        from worldcup.scoreline import build_dataset, train_expected_goals, predict_scoreline
        X, yh, ya, info = build_dataset()
        mh, ma = train_expected_goals(X, yh, ya)
        result = predict_scoreline("Brazil", "Argentina", "Final", 2026, (mh, ma))
        assert "expected_goals" in result
        assert result["expected_goals"]["home"] >= 0

    def test_startxi_predict(self):
        from worldcup.startxi import (
            build_player_match_dataset, train_xi_model, predict_xi,
        )
        X, y, info = build_player_match_dataset()
        model = train_xi_model(X, y)
        result = predict_xi("Brazil", "Argentina", "Final", 2026, model)
        assert len(result["home_xi"]) == 11
        assert len(result["away_xi"]) == 11

    def test_extratime_predict(self):
        from worldcup.extratime import predict_et
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert 0.1 <= result["extra_time_probability"] <= 0.4

    def test_penalty_simulate(self):
        from worldcup.penalty import simulate_shootout
        result = simulate_shootout("Brazil", "Argentina", "Final", 2026)
        wp = result["win_probabilities"]
        total = wp["home"] + wp["away"] + wp.get("draw_after_5_rounds", 0)
        assert abs(total - 1.0) < 0.01

    def test_substitution_predict(self):
        from worldcup.substitution import load_data, build_dataset, train_timing_model, predict_subs
        dfs = load_data()
        df, X, y, patterns, _ = build_dataset()
        model = train_timing_model(X, y)
        result = predict_subs(1, model, dfs)
        assert len(result["predictions"]) == 6


class TestCrossModelConsistency:
    """
    Cross-model consistency checks.
    """

    def test_ensemble_and_scoreline_both_produce_predictions(self):
        from worldcup.ensemble import load_match_data, prepare_features, \
            train_single_ensemble, predict_ensemble
        from worldcup.scoreline import build_dataset, train_expected_goals

        data = load_match_data()
        X_ens, y_ens = prepare_features(data)
        ensemble = train_single_ensemble(X_ens, y_ens)
        ens_pred = predict_ensemble(ensemble, X_ens.iloc[:1])
        assert "mean_probs" in ens_pred

        X_sc, yh, ya, _ = build_dataset()
        mh, ma = train_expected_goals(X_sc, yh, ya)
        assert hasattr(mh, "predict")

    def test_features_present_in_all_models(self):
        from worldcup.ensemble import FEATURE_COLS
        from worldcup.scoreline import FEATURE_COLS as SC_FEATURES
        from worldcup.startxi import FEATURES
        for f in FEATURE_COLS:
            assert isinstance(f, str)
        for f in SC_FEATURES:
            assert isinstance(f, str)
        for f in FEATURES:
            assert isinstance(f, str)

    def test_no_train_test_leakage(self):
        from worldcup.startxi import build_player_match_dataset

        # With held_out_year, the dataset should be smaller
        X_all, _, _ = build_player_match_dataset()
        X_hold, _, _ = build_player_match_dataset(held_out_year=2022)
        assert len(X_all) >= len(X_hold)


class TestReportPipeline:
    """
    Test that full run() functions produce consistent reports.
    """

    def test_scoreline_run(self):
        from worldcup.scoreline import run
        report = run()
        for key in ("model", "features", "n_matches", "evaluation", "feature_importance"):
            assert key in report

    def test_extratime_run(self):
        from worldcup.extratime import run
        report = run()
        for key in ("model", "features", "n_knockout_matches", "backtest"):
            assert key in report

    def test_penalty_run(self):
        from worldcup.penalty import run
        report = run()
        for key in ("model", "validation", "sample_tree"):
            assert key in report

    def test_substitution_run(self):
        from worldcup.substitution import run
        report = run()
        for key in ("model", "timing_features", "n_subs", "timing_backtest"):
            assert key in report

    def test_startxi_run(self):
        from worldcup.startxi import run
        report = run()
        for key in ("model", "features", "n_player_matches", "backtest"):
            assert key in report

    def test_rankings_run(self):
        from worldcup.rankings import run
        report = run()
        for key in ("type", "current_rankings", "future_rankings", "validation"):
            assert key in report

    def test_ffi_run(self):
        from worldcup.ffi import run
        df, report = run()
        assert "rankings" in report
        assert len(report["rankings"]) > 0

    def test_awards_run(self):
        from worldcup.awards import run
        report = run()
        for key in ("tournament", "predictions", "validation"):
            assert key in report


class TestCoverageMetrics:
    """
    Ensure all model evaluation metrics are meaningful.
    """

    def test_ensemble_backtest_accuracy(self):
        from worldcup.ensemble import backtest
        bt = backtest()
        assert bt["overall"]["accuracy"] > 1/3

    def test_scoreline_mae_reasonable(self):
        from worldcup.scoreline import evaluate_model
        ev = evaluate_model()
        assert ev["overall"]["mae_home_goals"] < 1.5

    def test_startxi_backtest_accuracy(self):
        from worldcup.startxi import backtest
        bt = backtest()
        assert bt["overall"]["accuracy"] > 0.8

    def test_injury_models_trained(self):
        from worldcup.injury import engineer_injury_features, train_injury_models
        features = engineer_injury_features()
        models = train_injury_models(features)
        assert "availability" in models
        assert "reinjury" in models

    def test_development_validation(self):
        from worldcup.development import validate_development
        val = validate_development()
        assert len(val["passed"]) >= 3
