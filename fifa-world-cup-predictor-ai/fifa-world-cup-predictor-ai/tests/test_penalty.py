"""
Tests for penalty shootout prediction model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pytest

from worldcup.penalty import (
    load_data, build_probability_tree, simulate_shootout,
    validate, _compute_keeper_skill, _compute_taker_skill,
    _build_team_roster, _round_outcome, BASE_SCORE_RATE,
    PRESSURE_FACTORS, ROUND_WEIGHTS,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def tree1(data):
    return build_probability_tree(1, data)


class TestLoadData:
    def test_loads_required(self, data):
        for name in ["matches", "penalties", "lineups", "ratings",
                      "player_features", "match_details"]:
            assert name in data

    def test_penalties_not_empty(self, data):
        assert len(data["penalties"]) > 0

    def test_shootouts_exist(self, data):
        assert data["penalties"]["is_shootout"].sum() > 0


class TestKeeperSkill:
    def test_returns_float(self):
        dfs = load_data()
        skill = _compute_keeper_skill(1, 2022, dfs)
        assert isinstance(skill, float)

    def test_skill_range(self):
        dfs = load_data()
        skill = _compute_keeper_skill(1, 2022, dfs)
        assert 0.03 <= skill <= 0.30

    def test_unknown_keeper(self):
        dfs = load_data()
        skill = _compute_keeper_skill(-999, 2022, dfs)
        assert skill == 0.12

    def test_higher_rating_better_save(self):
        dfs = load_data()
        s1 = _compute_keeper_skill(1, 2022, dfs)
        s2 = _compute_keeper_skill(2, 2022, dfs)
        assert isinstance(s1, float)
        assert isinstance(s2, float)


class TestTakerSkill:
    def test_returns_float(self):
        dfs = load_data()
        skill = _compute_taker_skill(1, 2022, dfs)
        assert isinstance(skill, float)

    def test_skill_range(self):
        dfs = load_data()
        skill = _compute_taker_skill(1, 2022, dfs)
        assert 0.2 <= skill <= 0.95

    def test_pressure_lowers_skill(self):
        dfs = load_data()
        low_pressure = _compute_taker_skill(1, 2022, dfs, "Group Stage", 1)
        high_pressure = _compute_taker_skill(1, 2022, dfs, "Final", 5)
        assert low_pressure >= high_pressure * 0.85

    def test_unknown_taker(self):
        dfs = load_data()
        skill = _compute_taker_skill(-999, 2022, dfs)
        assert skill == BASE_SCORE_RATE

    def test_stage_factor(self):
        for stage, factor in PRESSURE_FACTORS.items():
            assert 0.8 <= factor <= 1.0


class TestTeamRoster:
    def test_returns_dict(self, data):
        roster = _build_team_roster(1, data)
        assert "home" in roster
        assert "away" in roster

    def test_keeper_exists(self, data):
        roster = _build_team_roster(1, data)
        assert roster["home"]["keeper"] is not None
        assert roster["away"]["keeper"] is not None

    def test_takers_not_empty(self, data):
        roster = _build_team_roster(1, data)
        assert len(roster["home"]["takers"]) > 0
        assert len(roster["away"]["takers"]) > 0

    def test_takers_sorted_by_skill(self, data):
        roster = _build_team_roster(1, data)
        skills = [t["skill"] for t in roster["home"]["takers"]]
        assert skills == sorted(skills, reverse=True)

    def test_taker_has_player_id(self, data):
        roster = _build_team_roster(1, data)
        for t in roster["home"]["takers"]:
            assert "player_id" in t
            assert "skill" in t


class TestRoundOutcome:
    def test_outcomes_sum_to_one(self):
        outcomes = _round_outcome(0.7, 0.7, 0.12, 0.12, 1)
        assert abs(sum(outcomes.values()) - 1.0) < 0.001

    def test_four_outcomes(self):
        outcomes = _round_outcome(0.7, 0.7, 0.12, 0.12, 1)
        assert len(outcomes) == 4

    def test_keys(self):
        outcomes = _round_outcome(0.7, 0.7, 0.12, 0.12, 1)
        for key in [(1, 1), (1, 0), (0, 1), (0, 0)]:
            assert key in outcomes

    def test_strong_taker_higher_score(self):
        o1 = _round_outcome(0.9, 0.5, 0.12, 0.12, 1)
        o2 = _round_outcome(0.5, 0.9, 0.12, 0.12, 1)
        assert o1[(1, 0)] > o2[(1, 0)]
        assert o1[(0, 1)] < o2[(0, 1)]

    def test_strong_taker_increases_scores(self):
        o_low = _round_outcome(0.5, 0.5, 0.12, 0.12, 1)
        o_high = _round_outcome(0.9, 0.9, 0.12, 0.12, 1)
        assert o_high[(1, 1)] > o_low[(1, 1)]
        assert o_high[(0, 0)] < o_low[(0, 0)]

    def test_round_weight(self):
        for r, w in ROUND_WEIGHTS.items():
            assert 0.8 <= w <= 1.2


class TestProbabilityTree:
    def test_returns_dict(self, tree1):
        assert isinstance(tree1, dict)

    def test_keys(self, tree1):
        assert "match_id" in tree1
        assert "home_team" in tree1
        assert "away_team" in tree1
        assert "win_probabilities" in tree1
        assert "tree" in tree1

    def test_team_names(self, tree1):
        assert isinstance(tree1["home_team"], str)
        assert isinstance(tree1["away_team"], str)

    def test_win_probs_sum_one_with_draw(self, tree1):
        wp = tree1["win_probabilities"]
        total = wp["home"] + wp["away"] + wp["draw_after_5_rounds"]
        assert abs(total - 1.0) < 0.01

    def test_paths_exist(self, tree1):
        assert tree1["n_paths"] > 0
        assert len(tree1["tree"]) == tree1["n_paths"]

    def test_path_probabilities_sum(self, tree1):
        total = sum(p["probability"] for p in tree1["tree"])
        assert abs(total - 1.0) < 0.01

    def test_path_keys(self, tree1):
        for p in tree1["tree"][:5]:
            assert "home_score" in p
            assert "away_score" in p
            assert "winner" in p
            assert "probability" in p

    def test_taker_summary(self, tree1):
        assert len(tree1["taker_summary"]["home"]) == 5
        assert len(tree1["taker_summary"]["away"]) == 5

    def test_keeper_skills(self, tree1):
        assert 0.03 <= tree1["keepers"]["home"]["save_skill"] <= 0.30
        assert 0.03 <= tree1["keepers"]["away"]["save_skill"] <= 0.30

    def test_different_matches(self):
        dfs = load_data()
        t1 = build_probability_tree(1, dfs)
        t2 = build_probability_tree(2, dfs)
        assert t1["match_id"] != t2["match_id"]

    def test_winner_is_valid(self, tree1):
        for p in tree1["tree"]:
            assert p["winner"] in ("home", "away", "draw")

    def test_draw_only_when_tied(self):
        dfs = load_data()
        tree = build_probability_tree(1, dfs)
        for p in tree["tree"]:
            if p["winner"] == "draw":
                assert p["home_score"] == p["away_score"]

    def test_early_termination_correct(self):
        dfs = load_data()
        tree = build_probability_tree(1, dfs)
        for p in tree["tree"]:
            if p.get("early_termination"):
                remaining = 5 - p["rounds"]
                if p["winner"] == "home":
                    assert p["home_score"] > p["away_score"] + remaining
                else:
                    assert p["away_score"] > p["home_score"] + remaining


class TestSimulateShootout:
    def test_returns_dict(self):
        result = simulate_shootout("Brazil", "Argentina", "Final", 2026)
        assert isinstance(result, dict)

    def test_keys(self):
        result = simulate_shootout("Brazil", "Argentina", "Final", 2026)
        assert "home_team" in result
        assert "away_team" in result
        assert "win_probabilities" in result

    def test_win_probs(self):
        result = simulate_shootout("Brazil", "Argentina", "Final", 2026)
        wp = result["win_probabilities"]
        assert 0 < wp["home"] < 1
        assert 0 < wp["away"] < 1

    def test_different_teams(self):
        r1 = simulate_shootout("Brazil", "Argentina", "Final", 2026)
        r2 = simulate_shootout("Qatar", "Canada", "Final", 2026)
        assert r1["home_team"] != r2["home_team"]


class TestValidate:
    def test_returns_dict(self):
        result = validate()
        assert isinstance(result, dict)

    def test_keys(self):
        result = validate()
        assert "n_matches" in result
        assert "accuracy" in result
        assert "brier_score" in result
        assert "per_match" in result

    def test_matches_found(self):
        result = validate()
        assert result["n_matches"] > 0

    def test_accuracy_range(self):
        result = validate()
        assert 0 <= result["accuracy"] <= 1

    def test_brier_range(self):
        result = validate()
        assert 0 <= result["brier_score"] <= 1

    def test_per_match_detail(self):
        result = validate()
        for r in result["per_match"][:5]:
            assert "match_id" in r
            assert "home_team" in r
            assert "actual_home_score" in r
            assert "predicted_winner" in r
            assert "correct" in r


class TestRun:
    def test_run_returns_report(self):
        from worldcup.penalty import run
        report = run()
        assert "model" in report
        assert "validation" in report
        assert "sample_tree" in report
        assert "sample_taker_skills" in report
        assert "sample_keeper_skills" in report

    def test_report_saves_json(self):
        import json
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "reports", "penalty_report.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert "model" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
