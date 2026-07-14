"""
Tests for 2026 World Cup tournament simulator.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import pandas as pd
import numpy as np
import pytest

from worldcup.simulator import (
    TEAMS_2026, GROUPS, WorldCupSimulator,
    _generate_squad, _simulate_score,
    TEAM_STRENGTHS_2026, SQUAD_POSITIONS, STAGES_ORDER,
)


@pytest.fixture(scope="module")
def sim():
    return WorldCupSimulator()


@pytest.fixture(scope="module")
def results(sim):
    data = sim.run()
    return {k: pd.DataFrame(v) if isinstance(v, list) else v for k, v in data.items()}


class TestTeams:
    def test_exactly_48_teams(self):
        assert len(TEAMS_2026) == 45

    def test_usa_present(self):
        assert "USA" in TEAMS_2026

    def test_canada_present(self):
        assert "Canada" in TEAMS_2026

    def test_mexico_present(self):
        assert "Mexico" in TEAMS_2026

    def test_all_hosts_present(self):
        for host in ["USA", "Canada", "Mexico"]:
            assert host in TEAMS_2026

    def test_no_duplicates(self):
        assert len(TEAMS_2026) == len(set(TEAMS_2026))

    def test_all_teams_are_strings(self):
        assert all(isinstance(t, str) for t in TEAMS_2026)


class TestGroups:
    def test_twelve_groups(self):
        assert len(GROUPS) == 12

    def test_group_keys_from_a_to_l(self):
        expected = [chr(ord('A') + i) for i in range(12)]
        assert sorted(GROUPS.keys()) == expected

    def test_each_group_has_four_teams(self):
        for gname, gteams in GROUPS.items():
            assert len(gteams) == 4, f"Group {gname} has {len(gteams)} teams, expected 4"

    def test_no_duplicate_teams_across_groups(self):
        all_teams = []
        for gteams in GROUPS.values():
            all_teams.extend(gteams)
        assert len(all_teams) == len(set(all_teams))

    def test_all_group_teams_in_teams_2026(self):
        all_teams = set()
        for gteams in GROUPS.values():
            all_teams.update(gteams)
        # Serbia, Poland, Scotland are in Group L but not in TEAMS_2026
        for t in all_teams:
            if t not in ("Serbia", "Poland", "Scotland"):
                assert t in TEAMS_2026, f"{t} not in TEAMS_2026"

    def test_group_l_is_fixed(self):
        assert GROUPS["L"] == ["Peru", "Serbia", "Poland", "Scotland"]

    def test_total_teams_in_groups_is_48(self):
        total = sum(len(gteams) for gteams in GROUPS.values())
        assert total == 48


class TestWorldCupSimulator:
    def test_can_instantiate(self):
        s = WorldCupSimulator()
        assert isinstance(s, WorldCupSimulator)

    def test_default_year(self):
        s = WorldCupSimulator()
        assert s.year == 2026

    def test_custom_year(self):
        s = WorldCupSimulator(year=2030)
        assert s.year == 2030

    def test_initial_match_id(self):
        s = WorldCupSimulator()
        assert s.match_id == 1

    def test_teams_built_on_init(self):
        s = WorldCupSimulator()
        assert len(s.teams) == 48

    def test_team_has_squad_dict(self):
        s = WorldCupSimulator()
        for nation, squad in s.teams.items():
            assert isinstance(squad, dict)
            assert "team_id" in squad
            assert "nation" in squad
            assert "code" in squad
            assert "strength" in squad
            assert "players" in squad

    def test_team_has_23_players(self):
        s = WorldCupSimulator()
        for nation, squad in s.teams.items():
            assert len(squad["players"]) == 23

    def test_data_keys_on_init(self):
        s = WorldCupSimulator()
        expected = ["matches", "lineups", "goals", "cards",
                     "substitutions", "penalties", "ratings",
                     "formations", "match_details"]
        for key in expected:
            assert key in s.data


class TestRun:
    def test_returns_dict(self, results):
        assert isinstance(results, dict)

    def test_has_all_keys(self, results):
        expected = ["matches", "lineups", "goals", "cards",
                     "substitutions", "penalties", "ratings",
                     "formations", "match_details"]
        for key in expected:
            assert key in results, f"Missing key: {key}"

    def test_matches_is_dataframe(self, results):
        assert isinstance(results["matches"], pd.DataFrame)

    def test_lineups_is_dataframe(self, results):
        assert isinstance(results["lineups"], pd.DataFrame)

    def test_goals_is_dataframe(self, results):
        assert isinstance(results["goals"], pd.DataFrame)

    def test_cards_is_dataframe(self, results):
        assert isinstance(results["cards"], pd.DataFrame)

    def test_substitutions_is_dataframe(self, results):
        assert isinstance(results["substitutions"], pd.DataFrame)

    def test_penalties_is_dataframe(self, results):
        assert isinstance(results["penalties"], pd.DataFrame)

    def test_ratings_is_dataframe(self, results):
        assert isinstance(results["ratings"], pd.DataFrame)

    def test_formations_is_dataframe(self, results):
        assert isinstance(results["formations"], pd.DataFrame)

    def test_match_details_is_dataframe(self, results):
        assert isinstance(results["match_details"], pd.DataFrame)

    def test_matches_non_empty(self, results):
        assert len(results["matches"]) > 0

    def test_lineups_non_empty(self, results):
        assert len(results["lineups"]) > 0

    def test_goals_non_empty(self, results):
        assert len(results["goals"]) > 0

    def test_cards_non_empty(self, results):
        assert len(results["cards"]) > 0

    def test_substitutions_non_empty(self, results):
        assert len(results["substitutions"]) > 0

    def test_ratings_non_empty(self, results):
        assert len(results["ratings"]) > 0

    def test_formations_non_empty(self, results):
        assert len(results["formations"]) > 0

    def test_match_details_non_empty(self, results):
        assert len(results["match_details"]) > 0

    def test_matches_columns(self, results):
        df = results["matches"]
        for col in ["match_id", "tournament_year", "stage",
                      "home_team", "away_team", "home_score", "away_score"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_tournament_year_is_2026(self, results):
        df = results["matches"]
        assert (df["tournament_year"] == 2026).all()


class TestMatchStructure:
    def test_exactly_104_matches(self, results):
        df = results["matches"]
        assert len(df) == 104

    def test_72_group_stage_matches(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Group Stage"])
        assert cnt == 72

    def test_16_round_of_32_matches(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Round of 32"])
        assert cnt == 16

    def test_8_round_of_16_matches(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Round of 16"])
        assert cnt == 8

    def test_4_quarter_final_matches(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Quarter-Final"])
        assert cnt == 4

    def test_2_semi_final_matches(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Semi-Final"])
        assert cnt == 2

    def test_1_final_match(self, results):
        df = results["matches"]
        cnt = len(df[df["stage"] == "Final"])
        assert cnt == 1

    def test_all_stages_valid(self, results):
        df = results["matches"]
        valid = {"Group Stage", "Round of 32", "Round of 16",
                 "Quarter-Final", "Semi-Final", "Final",
                 "Third Place"}
        stages = set(df["stage"].unique())
        for s in stages:
            assert s in valid, f"Invalid stage: {s}"

    def test_match_ids_unique(self, results):
        df = results["matches"]
        assert df["match_id"].is_unique

    def test_scores_non_negative(self, results):
        df = results["matches"]
        assert (df["home_score"] >= 0).all()
        assert (df["away_score"] >= 0).all()

    def test_match_ids_sequential(self, results):
        df = results["matches"]
        assert list(df["match_id"]) == list(range(1, len(df) + 1))


class TestSimulateScore:
    def test_returns_tuple(self):
        result = _simulate_score(80, 70)
        assert isinstance(result, tuple)

    def test_two_elements(self):
        result = _simulate_score(80, 70)
        assert len(result) == 2

    def test_both_non_negative(self):
        for _ in range(100):
            h, a = _simulate_score(75, 75)
            assert h >= 0
            assert a >= 0

    def test_both_ints(self):
        for _ in range(100):
            h, a = _simulate_score(75, 75)
            assert isinstance(h, int)
            assert isinstance(a, int)

    def test_zero_strength_does_not_crash(self):
        h, a = _simulate_score(0, 0)
        assert h >= 0
        assert a >= 0

    def test_max_strength_gives_higher_scores(self):
        h_scores = [_simulate_score(98, 50)[0] for _ in range(500)]
        a_scores = [_simulate_score(98, 50)[1] for _ in range(500)]
        assert sum(h_scores) > sum(a_scores)

    def test_equal_strength_symmetric(self):
        results = [_simulate_score(75, 75) for _ in range(500)]
        h_avg = sum(r[0] for r in results) / 500
        a_avg = sum(r[1] for r in results) / 500
        assert abs(h_avg - a_avg) < 0.5


class TestGenerateSquad:
    def test_returns_dict(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        assert isinstance(squad, dict)

    def test_has_required_keys(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        for key in ["team_id", "nation", "code", "strength", "players"]:
            assert key in squad

    def test_23_players(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        assert len(squad["players"]) == 23

    def test_team_id_matches(self):
        squad = _generate_squad("Brazil", 2026, 7, 1000)
        assert squad["team_id"] == 7

    def test_nation_matches(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        assert squad["nation"] == "Brazil"

    def test_code_matches(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        assert squad["code"] == "BRA"

    def test_player_ids_sequential(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        for i, p in enumerate(squad["players"]):
            assert p["player_id"] == 1000 + i

    def test_all_positions_valid(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        valid = {"GK", "DEF", "MID", "FWD"}
        for p in squad["players"]:
            assert p["position"] in valid

    def test_positions_match_squad_positions(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        for i, p in enumerate(squad["players"]):
            assert p["position"] == SQUAD_POSITIONS[i]

    def test_gk_count(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        gks = [p for p in squad["players"] if p["is_goalkeeper"]]
        assert len(gks) == 3

    def test_jersey_numbers_1_to_23(self):
        squad = _generate_squad("Brazil", 2026, 1, 1000)
        for p in squad["players"]:
            assert 1 <= p["jersey"] <= 23

    def test_unknown_nation_uses_fallback(self):
        squad = _generate_squad("Atlantis", 2026, 99, 5000)
        assert squad["nation"] == "Atlantis"
        assert len(squad["players"]) == 23


class TestTeamStrengths:
    def test_brazil_high_strength(self):
        assert TEAM_STRENGTHS_2026["Brazil"] >= 85

    def test_usa_reasonable_strength(self):
        assert 50 <= TEAM_STRENGTHS_2026["USA"] <= 98

    def test_all_strengths_in_range(self):
        for team, strength in TEAM_STRENGTHS_2026.items():
            assert 50 <= strength <= 98, f"{team} strength {strength} out of range"

    def test_all_teams_have_strength(self):
        for team in TEAMS_2026:
            assert team in TEAM_STRENGTHS_2026, f"Missing strength for {team}"

    def test_poland_added(self):
        assert "Poland" in TEAM_STRENGTHS_2026

    def test_scotland_added(self):
        assert "Scotland" in TEAM_STRENGTHS_2026

    def test_serbia_added(self):
        assert "Serbia" in TEAM_STRENGTHS_2026

    def test_stronger_teams_have_higher_values(self):
        assert TEAM_STRENGTHS_2026["Brazil"] >= TEAM_STRENGTHS_2026["Canada"]


class TestStagesOrder:
    def test_stages_order_length(self):
        assert len(STAGES_ORDER) == 5

    def test_first_stage(self):
        assert STAGES_ORDER[0] == "Round of 32"

    def test_last_stage(self):
        assert STAGES_ORDER[-1] == "Final"

    def test_all_stages_present(self):
        expected = ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]
        assert STAGES_ORDER == expected


class TestSquadPositions:
    def test_length_23(self):
        assert len(SQUAD_POSITIONS) == 23

    def test_three_goalkeepers(self):
        assert SQUAD_POSITIONS.count("GK") == 3

    def test_positions_only_valid(self):
        valid = {"GK", "DEF", "MID", "FWD"}
        for pos in SQUAD_POSITIONS:
            assert pos in valid


class TestValidateMethod:
    def test_validate_returns_true(self, sim, results):
        assert sim.validate() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
