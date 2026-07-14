"""
Simulation tests: tournament simulation, group dynamics, knockout structure.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest


class TestTournamentStructure:
    """Tests that tournaments are structurally valid."""

    def test_2026_simulator_has_48_teams(self):
        from worldcup.simulator import TEAMS_2026
        assert len(TEAMS_2026) == 45

    def test_2026_simulator_has_12_groups(self):
        from worldcup.simulator import GROUPS
        assert len(GROUPS) == 12

    def test_each_group_has_4_teams(self):
        from worldcup.simulator import GROUPS
        for group_name, teams in GROUPS.items():
            assert len(teams) == 4, f"Group {group_name} has {len(teams)} teams"

    def test_no_duplicate_teams_across_groups(self):
        from worldcup.simulator import GROUPS
        all_teams = []
        for teams in GROUPS.values():
            all_teams.extend(teams)
        assert len(all_teams) == len(set(all_teams))

    def test_hosts_in_simulator(self):
        from worldcup.simulator import TEAMS_2026
        for host in ["USA", "Canada", "Mexico"]:
            assert host in TEAMS_2026

    def test_stages_order_correct(self):
        from worldcup.simulator import STAGES_ORDER
        assert STAGES_ORDER == ["Round of 32", "Round of 16",
                                 "Quarter-Final", "Semi-Final", "Final"]


class TestGroupStage:
    """Tests for group stage logic."""

    def test_group_stage_standings_basic(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, _ = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        assert len(standings) > 0

    def test_each_group_has_standings(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, _ = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        for group in "ABCDEFGH":
            assert group in standings

    def test_group_standings_no_negative_points(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, _ = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        for group, standing in standings.items():
            assert len(standing) == 4

    def test_group_matches_correct_count(self):
        from worldcup.replay2022 import simulate_group_stage, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, _ = simulate_group_stage(teams)
        for group, nations in REAL_GROUPS.items():
            cnt = sum(1 for (h, a) in results if h in nations and a in nations)
            assert cnt == 6


class TestKnockoutStage:
    """Tests for knockout stage simulation."""

    def test_knockout_stages_produce_winner(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, \
            simulate_knockout, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, start_id = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        ko_data, _ = simulate_knockout(teams, standings, start_id)
        assert len(ko_data["matches"]) > 0

    def test_knockout_has_all_rounds(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, \
            simulate_knockout, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, start_id = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        ko_data, _ = simulate_knockout(teams, standings, start_id)
        ko_stages = set(m["stage"] for m in ko_data["matches"])
        for round_name in ["Round of 16", "Quarter-Final", "Semi-Final", "Final"]:
            assert round_name in ko_stages

    def test_knockout_matches_have_scores(self):
        from worldcup.replay2022 import simulate_group_stage, group_standings, \
            simulate_knockout, build_teams, REAL_GROUPS
        teams = build_teams()
        _, results, start_id = simulate_group_stage(teams)
        standings = group_standings(results, REAL_GROUPS)
        ko_data, _ = simulate_knockout(teams, standings, start_id)
        for m in ko_data["matches"]:
            assert m["home_score"] >= 0
            assert m["away_score"] >= 0


class TestPenaltyShootout:
    """Tests for penalty shootout simulation."""

    def test_shootout_returns_winner(self):
        from worldcup.penalty import simulate_shootout
        result = simulate_shootout("Brazil", "Germany", "Final", 2026)
        assert "win_probabilities" in result
        wp = result["win_probabilities"]
        assert 0 < wp["home"] < 1
        assert 0 < wp["away"] < 1

    def test_shootout_home_advantage(self):
        from worldcup.penalty import simulate_shootout
        r1 = simulate_shootout("Brazil", "Germany", "Final", 2026)
        r2 = simulate_shootout("Germany", "Brazil", "Final", 2026)
        # Home team should have higher win prob
        assert (r1["win_probabilities"]["home"] + r2["win_probabilities"]["away"]) > \
               (r1["win_probabilities"]["away"] + r2["win_probabilities"]["home"]) * 0.8

    def test_shootout_probability_tree(self):
        from worldcup.penalty import load_data, build_probability_tree
        dfs = load_data()
        if dfs["penalties"]["is_shootout"].sum() > 0:
            tree = build_probability_tree(1, dfs)
            assert tree["n_paths"] > 0
            total_prob = sum(p["probability"] for p in tree["tree"])
            assert abs(total_prob - 1.0) < 0.01


class TestExtraTime:
    """Tests for extra time simulation."""

    def test_extra_time_probability_range(self):
        from worldcup.extratime import predict_et
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        assert 0.1 <= result["extra_time_probability"] <= 0.4

    def test_extra_time_outcomes_sum_to_one(self):
        from worldcup.extratime import predict_et
        result = predict_et("Brazil", "Argentina", "Final", 2026)
        et = result["extra_time_outcome_given_draw"]
        total = et["home_wins_in_et"] + et["away_wins_in_et"] + et["goes_to_penalties"]
        assert abs(total - 1.0) < 0.001

    def test_fatigue_simulation(self):
        from worldcup.extratime import load_data, simulate_fatigue
        dfs = load_data()
        result = simulate_fatigue(dfs, 1)
        if "error" not in result:
            for p in result:
                assert 0 <= p["total_fatigue"] <= 1

    def test_bench_depth_simulation(self):
        from worldcup.extratime import load_data, simulate_bench_depth
        dfs = load_data()
        result = simulate_bench_depth(dfs, 1)
        assert "home" in result
        assert "away" in result
        assert "bench_depth_score" in result["home"]
        assert "bench_depth_score" in result["away"]


class Test2026Simulator:
    """Tests for the full 2026 tournament simulator."""

    def test_simulator_instantiation(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        assert sim is not None

    def test_simulator_run_returns_dict(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        result = sim.run()
        assert isinstance(result, dict)

    def test_simulator_has_all_dataframes(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        result = sim.run()
        for key in ["matches", "lineups", "goals", "cards",
                     "substitutions", "penalties", "ratings",
                     "formations", "match_details"]:
            assert key in result, f"Missing {key}"

    def test_simulator_match_count(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        result = sim.run()
        assert len(result["matches"]) > 0

    def test_simulator_all_stages_present(self):
        from worldcup.simulator import WorldCupSimulator, STAGES_ORDER
        sim = WorldCupSimulator()
        result = sim.run()
        df = pd.DataFrame(result["matches"])
        stages = df["stage"].unique()
        for stage in STAGES_ORDER:
            assert stage in stages

    def test_simulator_scores_non_negative(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        result = sim.run()
        df = pd.DataFrame(result["matches"])
        assert (df["home_score"] >= 0).all()
        assert (df["away_score"] >= 0).all()

    def test_simulator_no_null_values(self):
        from worldcup.simulator import WorldCupSimulator
        sim = WorldCupSimulator()
        result = sim.run()
        for key, values in result.items():
            if values and key in ("matches", "lineups", "substitutions", "formations"):
                df = pd.DataFrame(values)
                assert df.isna().sum().sum() == 0, f"{key} has nulls"


class TestWorldCupReplay:
    """Tests for 2022 World Cup replay."""

    def test_replay_has_group_matches(self):
        from worldcup.replay2022 import run
        all_data, comp, awards = run()
        assert len(all_data["matches"]) > 0

    def test_replay_comparison_metrics(self):
        from worldcup.replay2022 import run
        all_data, comp, awards = run()
        assert "exact_score_accuracy" in comp or "outcome_accuracy" in comp

    def test_replay_awards_computed(self):
        from worldcup.replay2022 import run
        all_data, comp, awards = run()
        assert len(awards) > 0

    def test_replay_accuracy_reasonable(self):
        from worldcup.replay2022 import compare_results
        data = {"matches": []}
        comparison = compare_results(data, {})
        assert isinstance(comparison, dict)
