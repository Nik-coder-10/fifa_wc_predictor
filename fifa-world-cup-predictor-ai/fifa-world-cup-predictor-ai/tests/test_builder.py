"""
Tests for core dataset builder module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.builder import (
    _generate_squad, _simulate_score, _generate_match_events,
    _generate_lineups, _simulate_penalty_shootout,
    _is_knockout, _get_qualified_teams, build_worldcup_dataset,
)


class TestGenerateSquad:
    def test_returns_dict(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        assert isinstance(squad, dict)

    def test_has_23_players(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        assert len(squad["players"]) == 23

    def test_has_required_keys(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        for key in ["team_id", "nation", "code", "strength", "players"]:
            assert key in squad

    def test_position_counts(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        positions = [p["position"] for p in squad["players"]]
        for pos in ["GK", "DEF", "MID", "FWD"]:
            assert pos in positions

    def test_player_has_required_keys(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        for p in squad["players"]:
            for key in ["player_id", "player_name", "nation", "position", "jersey"]:
                assert key in p

    def test_shirt_numbers_1_to_23(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        jerseys = sorted([p["jersey"] for p in squad["players"]])
        assert jerseys == list(range(1, 24))

    def test_team_id_offset(self):
        squad1 = _generate_squad("Brazil", 2022, 10, 100)
        squad2 = _generate_squad("Germany", 2022, 20, 200)
        assert squad1["team_id"] == 10
        assert squad2["team_id"] == 20
        assert squad1["players"][0]["player_id"] == 100
        assert squad2["players"][0]["player_id"] == 200

    def test_fifa_code(self):
        squad = _generate_squad("Brazil", 2022, 1, 1)
        assert squad["code"] == "BRA"


class TestSimulateScore:
    def test_returns_tuple(self):
        result = _simulate_score(80, 75)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_non_negative(self):
        for _ in range(50):
            h, a = _simulate_score(80, 75)
            assert h >= 0 and a >= 0

    def test_stronger_home_tends_to_score_more(self):
        home_scores = [_simulate_score(95, 60)[0] for _ in range(100)]
        away_scores = [_simulate_score(60, 95)[1] for _ in range(100)]
        assert sum(home_scores) >= sum(away_scores) * 0.3

    def test_scores_reasonable_max(self):
        for _ in range(50):
            h, a = _simulate_score(90, 90)
            assert h <= 10 and a <= 10

    def test_equal_strength(self):
        results = [_simulate_score(75, 75) for _ in range(100)]
        avg_h = np.mean([r[0] for r in results])
        avg_a = np.mean([r[1] for r in results])
        assert abs(avg_h - avg_a) < 1.0


class TestGenerateMatchEvents:
    @pytest.fixture
    def home_team(self):
        return _generate_squad("Brazil", 2022, 1, 1)

    @pytest.fixture
    def away_team(self):
        return _generate_squad("Argentina", 2022, 2, 100)

    @pytest.fixture
    def events(self, home_team, away_team):
        return _generate_match_events(2, 1, home_team, away_team, 1)

    def test_returns_tuple_of_7(self, home_team, away_team, events):
        assert isinstance(events, tuple)
        assert len(events) == 7

    def test_first_is_goals_dataframe(self, home_team, away_team, events):
        pg = events[0]
        import pandas as pd
        assert isinstance(pg, pd.DataFrame)
        assert "match_id" in pg.columns

    def test_goal_count_matches_score(self, home_team, away_team):
        pg, pc, ps, pp, ratings, md, lu = _generate_match_events(3, 2, home_team, away_team, 1)
        home_goals = pg[pg["team"] == "home"]
        assert len(home_goals) == 3

    def test_events_have_match_id(self, home_team, away_team):
        pg, pc, ps, pp, ratings, md, lu = _generate_match_events(2, 1, home_team, away_team, 42)
        assert (pg["match_id"] == 42).all()
        assert (pc["match_id"] == 42).all()

    def test_minutes_in_range(self, home_team, away_team):
        pg, pc, ps, pp, ratings, md, lu = _generate_match_events(2, 1, home_team, away_team, 1)
        if len(pg) > 0:
            assert pg["minute"].between(1, 95).all()
        if len(pc) > 0:
            assert pc["minute"].between(1, 95).all()


class TestGenerateLineups:
    @pytest.fixture
    def home_squad(self):
        return _generate_squad("Brazil", 2022, 1, 1)

    @pytest.fixture
    def away_squad(self):
        return _generate_squad("Argentina", 2022, 2, 100)

    def test_returns_dataframe(self, home_squad, away_squad):
        lu = _generate_lineups(home_squad["players"][:11], away_squad["players"][:11],
                                home_squad, away_squad, 1)
        assert isinstance(lu, pd.DataFrame)

    def test_has_22_rows(self, home_squad, away_squad):
        lu = _generate_lineups(home_squad["players"][:11], away_squad["players"][:11],
                                home_squad, away_squad, 1)
        assert len(lu) == 22

    def test_has_all_starters(self, home_squad, away_squad):
        lu = _generate_lineups(home_squad["players"][:11], away_squad["players"][:11],
                                home_squad, away_squad, 1)
        ids = set(lu["player_id"])
        for p in home_squad["players"][:11]:
            assert p["player_id"] in ids
        for p in away_squad["players"][:11]:
            assert p["player_id"] in ids


class TestSimulatePenaltyShootout:
    @pytest.fixture
    def home_team(self):
        return _generate_squad("Brazil", 2022, 1, 1)

    @pytest.fixture
    def away_team(self):
        return _generate_squad("Argentina", 2022, 2, 100)

    def test_returns_list(self, home_team, away_team):
        pens = _simulate_penalty_shootout(1, home_team, away_team)
        assert isinstance(pens, list)

    def test_each_penalty_has_keys(self, home_team, away_team):
        pens = _simulate_penalty_shootout(1, home_team, away_team)
        for p in pens:
            for key in ["match_id", "player_id", "team", "scored",
                         "is_shootout", "shootout_round"]:
                assert key in p

    def test_has_10_or_more_penalties(self, home_team, away_team):
        pens = _simulate_penalty_shootout(1, home_team, away_team)
        assert len(pens) >= 10

    def test_match_id_consistent(self, home_team, away_team):
        pens = _simulate_penalty_shootout(42, home_team, away_team)
        assert all(p["match_id"] == 42 for p in pens)


class TestIsKnockout:
    def test_group_stage(self):
        assert _is_knockout("Group Stage") is False

    def test_round_of_16(self):
        assert _is_knockout("Round of 16") is True

    def test_quarter_final(self):
        assert _is_knockout("Quarter-Final") is True

    def test_semi_final(self):
        assert _is_knockout("Semi-Final") is True

    def test_final(self):
        assert _is_knockout("Final") is True

    def test_third_place(self):
        assert _is_knockout("Third Place") is False

    def test_group_phases(self):
        assert _is_knockout("Group A") is False
        assert _is_knockout("Group 1") is False


class TestGetQualifiedTeams:
    def test_returns_list(self):
        tournament = {"year": 2022, "teams": 32, "groups": 8}
        teams = _get_qualified_teams(tournament)
        assert isinstance(teams, list)

    def test_reasonable_count(self):
        tournament = {"year": 2022, "teams": 32, "groups": 8}
        teams = _get_qualified_teams(tournament)
        assert 30 <= len(teams) <= 34

    def test_1930_format(self):
        tournament = {"year": 1930, "teams": 13, "format": "knockout"}
        teams = _get_qualified_teams(tournament)
        assert 12 <= len(teams) <= 14


class TestBuildWorldCupDataset:
    @pytest.fixture(scope="module")
    def dfs(self):
        return build_worldcup_dataset()

    def test_returns_dict(self, dfs):
        assert isinstance(dfs, dict)

    def test_has_all_dataframes(self, dfs):
        for key in ["matches", "lineups", "goals", "cards",
                     "substitutions", "penalties", "ratings",
                     "formations", "match_details"]:
            assert key in dfs, f"Missing {key}"

    def test_matches_dataframe(self, dfs):
        assert isinstance(dfs["matches"], pd.DataFrame)
        assert len(dfs["matches"]) > 0

    def test_matches_columns(self, dfs):
        expected = {"match_id", "tournament_year", "stage",
                     "home_team", "away_team", "home_score", "away_score"}
        assert expected.issubset(dfs["matches"].columns)

    def test_all_22_tournaments(self, dfs):
        years = sorted(dfs["matches"]["tournament_year"].unique())
        expected = [1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970,
                    1974, 1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006,
                    2010, 2014, 2018, 2022]
        assert years == expected

    def test_total_matches_reasonable(self, dfs):
        n = len(dfs["matches"])
        assert 800 <= n <= 1000

    def test_scores_non_negative(self, dfs):
        assert (dfs["matches"]["home_score"] >= 0).all()
        assert (dfs["matches"]["away_score"] >= 0).all()

    def test_all_stages_present(self, dfs):
        stages = dfs["matches"]["stage"].unique()
        for stage in ["Group Stage", "Round of 16", "Quarter-Final",
                       "Semi-Final", "Final"]:
            assert stage in stages

    def test_ratings_dataframe(self, dfs):
        assert isinstance(dfs["ratings"], pd.DataFrame)
        assert len(dfs["ratings"]) > 0
        assert "rating" in dfs["ratings"].columns

    def test_goals_dataframe(self, dfs):
        assert isinstance(dfs["goals"], pd.DataFrame)
        if not dfs["goals"].empty:
            assert "minute" in dfs["goals"].columns

    def test_lineups_dataframe(self, dfs):
        assert isinstance(dfs["lineups"], pd.DataFrame)
        if not dfs["lineups"].empty:
            assert "position" in dfs["lineups"].columns

    def test_cards_dataframe(self, dfs):
        assert isinstance(dfs["cards"], pd.DataFrame)

    def test_substitutions_dataframe(self, dfs):
        assert isinstance(dfs["substitutions"], pd.DataFrame)

    def test_penalties_dataframe(self, dfs):
        assert isinstance(dfs["penalties"], pd.DataFrame)

    def test_formations_dataframe(self, dfs):
        assert isinstance(dfs["formations"], pd.DataFrame)

    def test_match_details_dataframe(self, dfs):
        assert isinstance(dfs["match_details"], pd.DataFrame)
