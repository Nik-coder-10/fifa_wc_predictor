"""
Tests for 2022 World Cup replay module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.replay2022 import (
    get_player_names, build_teams, simulate_score,
    generate_ratings, simulate_group_stage, group_standings,
    simulate_knockout, compute_awards, compare_results, run,
)


class TestGetPlayerNames:
    def test_returns_list(self):
        names = get_player_names("Brazil")
        assert isinstance(names, list)

    def test_has_23_players(self):
        names = get_player_names("Brazil")
        assert len(names) == 23

    def test_unknown_nation(self):
        names = get_player_names("Atlantis")
        assert len(names) == 23


class TestBuildTeams:
    def test_returns_dict(self):
        teams = build_teams()
        assert isinstance(teams, dict)

    def test_has_expected_teams(self):
        teams = build_teams()
        for nation in ["Brazil", "Argentina", "France"]:
            assert nation in teams

    def test_each_team_has_players(self):
        teams = build_teams()
        for name, team in teams.items():
            assert len(team["players"]) == 23
            assert "strength" in team

    def test_player_has_required_keys(self):
        teams = build_teams()
        for team in teams.values():
            for p in team["players"]:
                for key in ["player_id", "player_name", "position", "jersey"]:
                    assert key in p


class TestSimulateScore:
    def test_returns_tuple(self):
        result = simulate_score(80, 75)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_non_negative(self):
        for _ in range(20):
            h, a = simulate_score(80, 75)
            assert h >= 0 and a >= 0


class TestGenerateRatings:
    def test_returns_dict(self):
        team = {"players": [{"player_id": i} for i in range(23)]}
        ratings = generate_ratings(1, team, team, 2, 1, [], [])
        assert isinstance(ratings, dict)

    def test_has_all_players(self):
        team = {"players": [{"player_id": i} for i in range(23)]}
        ratings = generate_ratings(1, team, team, 2, 1, [], [])
        for i in range(23):
            assert i in ratings

    def test_rating_in_range(self):
        team = {"players": [{"player_id": i} for i in range(23)]}
        ratings = generate_ratings(1, team, team, 2, 1, [], [])
        for pid, rd in ratings.items():
            assert 3.0 <= rd["rating"] <= 10.0


class TestSimulateGroupStage:
    def test_returns_tuple_of_3(self):
        teams = build_teams()
        result = simulate_group_stage(teams)
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_data_has_matches(self):
        teams = build_teams()
        data, results, mid = simulate_group_stage(teams)
        assert "matches" in data
        assert len(data["matches"]) > 0

    def test_48_group_matches(self):
        teams = build_teams()
        data, results, mid = simulate_group_stage(teams)
        assert len(data["matches"]) == 48


class TestRun:
    def test_returns_tuple_of_3(self):
        result = run()
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_first_is_dict(self):
        all_data, comp, awards = run()
        assert isinstance(all_data, dict)

    def test_second_has_accuracy(self):
        all_data, comp, awards = run()
        assert "total_matches" in comp
        assert "outcome_accuracy" in comp

    def test_third_has_awards(self):
        all_data, comp, awards = run()
        assert isinstance(awards, dict)
