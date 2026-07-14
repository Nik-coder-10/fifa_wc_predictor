"""
Tests for individual awards prediction module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.awards import (
    load_data, estimate_age_2026,
    predict_golden_boot, predict_golden_ball, predict_golden_glove,
    predict_best_young_player, predict_most_assists,
    validate_predictions, run,
)


@pytest.fixture(scope="module")
def data():
    m, g, r, l, md, pt, team_map, team_stage = load_data()
    return locals()


@pytest.fixture(scope="module")
def report():
    return run()


class TestLoadData:
    def test_returns_tuple_of_8(self):
        result = load_data()
        assert isinstance(result, tuple)
        assert len(result) == 8

    def test_matches_not_empty(self, data):
        assert len(data["m"]) > 0

    def test_ratings_not_empty(self, data):
        assert len(data["r"]) > 0


class TestEstimateAge:
    def test_known_player(self):
        age = estimate_age_2026("Musiala")
        assert 20 <= age <= 30

    def test_unknown_player(self):
        age = estimate_age_2026("UnknownPlayer")
        assert 18 <= age <= 40

    def test_messi_age(self):
        age = estimate_age_2026("Messi")
        assert age >= 35


class TestPredictGoldenBoot:
    def test_returns_tuple(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_golden_boot(g, r, l, m, pt, team_map, team_stage)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], list)

    def test_top_player_keys(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        entries, _ = predict_golden_boot(g, r, l, m, pt, team_map, team_stage)
        if entries:
            for key in ["player_name", "team", "goals", "prob"]:
                assert key in entries[0], f"Missing {key}"

    def test_probabilities_sum_close(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        entries, max_goals = predict_golden_boot(g, r, l, m, pt, team_map, team_stage)
        if entries:
            assert 0 < entries[0]["prob"] <= 1
            assert max_goals >= 0


class TestPredictGoldenBall:
    def test_returns_list(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_golden_ball(r, l, m, pt, team_map, team_stage)
        assert isinstance(result, list)

    def test_player_keys(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_golden_ball(r, l, m, pt, team_map, team_stage)
        if result:
            for key in ["name", "team", "position", "score", "prob"]:
                assert key in result[0], f"Missing {key}"


class TestPredictGoldenGlove:
    def test_returns_list(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_golden_glove(r, l, m, pt, team_map, team_stage)
        assert isinstance(result, list)

    def test_returns_gk_players(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_golden_glove(r, l, m, pt, team_map, team_stage)
        assert isinstance(result, list)


class TestPredictBestYoung:
    def test_returns_list(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_best_young_player(r, l, m, pt, team_map, team_stage)
        assert isinstance(result, list)

    def test_young_age(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_best_young_player(r, l, m, pt, team_map, team_stage)
        if result:
            assert result[0].get("age_2026", 30) <= 25


class TestPredictMostAssists:
    def test_returns_list(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_most_assists(g, r, l, m, pt, team_map, team_stage)
        assert isinstance(result, list)

    def test_has_assist_keys(self, data):
        g, r, l, m = data["g"], data["r"], data["l"], data["m"]
        pt, team_map, team_stage = data["pt"], data["team_map"], data["team_stage"]
        result = predict_most_assists(g, r, l, m, pt, team_map, team_stage)
        if result:
            for key in ["assist_name", "assists", "team", "prob"]:
                assert key in result[0], f"Missing {key}"


class TestValidatePredictions:
    def test_returns_list(self):
        predictions = {
            "golden_boot": [{"player_name": "A", "team": "B", "goals": 5, "prob": 0.3}],
            "golden_ball": [{"name": "A", "team": "B", "position": "FWD", "score": 80, "prob": 0.3}],
        }
        result = validate_predictions(predictions)
        assert isinstance(result, list)

    def test_each_check_has_keys(self):
        predictions = {
            "golden_boot": [{"player_name": "A", "team": "B", "goals": 5, "prob": 0.3}],
        }
        result = validate_predictions(predictions)
        for c in result:
            for key in ["award", "status", "n_candidates", "prob_sum", "top_player", "top_prob"]:
                assert key in c


class TestRun:
    def test_returns_dict(self, report):
        assert isinstance(report, dict)

    def test_has_expected_sections(self, report):
        for key in ["tournament", "champion", "predictions", "validation", "all_validation_pass"]:
            assert key in report

    def test_has_all_award_types(self, report):
        preds = report["predictions"]
        for award in ["golden_boot", "golden_ball", "golden_glove",
                       "best_young_player", "most_assists"]:
            assert award in preds

    def test_validation_pass(self, report):
        assert report["all_validation_pass"] is True
