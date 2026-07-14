"""
Tests for training dataset generators.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.training import (
    load_worldcup_data, generate_match_outcome_dataset,
    generate_player_performance_dataset,
    generate_tournament_summary, generate_all_training_datasets,
)


class TestLoadWorldCupData:
    def test_returns_dict(self):
        data = load_worldcup_data()
        assert isinstance(data, dict)

    def test_has_expected_keys(self):
        data = load_worldcup_data()
        for key in ["matches", "lineups", "goals", "cards", "substitutions",
                     "penalties", "ratings", "formations", "match_details"]:
            assert key in data

    def test_matches_not_empty(self):
        data = load_worldcup_data()
        assert len(data["matches"]) > 0

    def test_ratings_not_empty(self):
        data = load_worldcup_data()
        assert len(data["ratings"]) > 0

    def test_all_dataframes(self):
        data = load_worldcup_data()
        for name, df in data.items():
            assert isinstance(df, pd.DataFrame), f"{name} is not DataFrame"


class TestGenerateMatchOutcome:
    def test_returns_dataframe(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        expected = {"match_id", "home_strength", "away_strength",
                     "strength_diff", "is_knockout", "home_win", "draw", "away_win"}
        assert expected.issubset(df.columns)

    def test_strength_diff_computed(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        assert (df["strength_diff"] == df["home_strength"] - df["away_strength"]).all()

    def test_non_empty(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        assert len(df) > 0

    def test_win_draw_loss_are_binary(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        for col in ["home_win", "draw", "away_win"]:
            assert df[col].isin({0, 1}).all()

    def test_knockout_flag(self):
        dfs = load_worldcup_data()
        df = generate_match_outcome_dataset(dfs)
        assert df["is_knockout"].isin({0, 1}).all()

    def test_handles_empty_input(self):
        df = generate_match_outcome_dataset({"matches": pd.DataFrame()})
        assert isinstance(df, pd.DataFrame)


class TestGeneratePlayerPerformance:
    def test_returns_dataframe(self):
        dfs = load_worldcup_data()
        df = generate_player_performance_dataset(dfs)
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self):
        dfs = load_worldcup_data()
        df = generate_player_performance_dataset(dfs)
        expected = {"player_id", "match_id", "rating"}
        assert expected.issubset(df.columns)

    def test_non_empty(self):
        dfs = load_worldcup_data()
        df = generate_player_performance_dataset(dfs)
        assert len(df) > 0

    def test_ratings_in_range(self):
        dfs = load_worldcup_data()
        df = generate_player_performance_dataset(dfs)
        assert df["rating"].between(1, 10).all()


class TestGenerateTournamentSummary:
    def test_returns_dataframe(self):
        dfs = load_worldcup_data()
        df = generate_tournament_summary(dfs)
        assert isinstance(df, pd.DataFrame)

    def test_has_tournament_year(self):
        dfs = load_worldcup_data()
        df = generate_tournament_summary(dfs)
        assert "tournament_year" in df.columns

    def test_non_empty(self):
        dfs = load_worldcup_data()
        df = generate_tournament_summary(dfs)
        assert len(df) > 0


class TestGenerateAll:
    def test_returns_dict(self):
        result = generate_all_training_datasets()
        assert isinstance(result, dict)

    def test_has_all_datasets(self):
        result = generate_all_training_datasets()
        for key in ["match_outcome", "player_performance", "tournament_summary"]:
            assert key in result

    def test_all_are_dataframes(self):
        result = generate_all_training_datasets()
        for name, df in result.items():
            assert isinstance(df, pd.DataFrame), f"{name} is not DataFrame"
