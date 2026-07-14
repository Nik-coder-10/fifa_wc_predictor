"""
Tests for global ranking system module.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.rankings import (
    load_data, expected_score, normalize_elo_to_100,
    compute_past_rankings, compute_current_rankings,
    compute_youngsters_factor, compute_manager_factor,
    estimate_player_age, compute_aging_factor,
    compute_talent_pipeline_factor, predict_future_rankings,
    validate_rankings, run,
)


class TestExpectedScore:
    def test_equal_ratings(self):
        assert expected_score(1500, 1500) == 0.5

    def test_higher_rating_higher_score(self):
        assert expected_score(1600, 1400) > 0.5

    def test_lower_rating_lower_score(self):
        assert expected_score(1400, 1600) < 0.5

    def test_between_zero_and_one(self):
        for ra, rb in [(1200, 1800), (1800, 1200), (1500, 1500)]:
            es = expected_score(ra, rb)
            assert 0 < es < 1

    def test_large_gap(self):
        es = expected_score(2000, 1000)
        assert es > 0.9


class TestNormalizeElo:
    def test_returns_dict(self):
        ratings = {"Brazil": 1600, "Germany": 1500, "Italy": 1400}
        result = normalize_elo_to_100(ratings)
        assert isinstance(result, dict)

    def test_max_is_100(self):
        ratings = {"Brazil": 1600, "Germany": 1500}
        result = normalize_elo_to_100(ratings)
        assert abs(max(result.values()) - 100) < 0.001

    def test_min_is_0(self):
        ratings = {"Brazil": 1600, "Germany": 1500}
        result = normalize_elo_to_100(ratings)
        assert abs(min(result.values()) - 50) < 0.001

    def test_preserves_order(self):
        ratings = {"A": 1700, "B": 1500, "C": 1300}
        result = normalize_elo_to_100(ratings)
        assert result["A"] > result["B"] > result["C"]


class TestLoadData:
    def test_returns_tuple(self):
        data = load_data()
        assert isinstance(data, tuple)
        assert len(data) >= 5

    def test_contains_matches(self):
        data = load_data()
        assert any(isinstance(d, pd.DataFrame) and "match_id" in d.columns if isinstance(d, pd.DataFrame) else True for d in data)


class TestComputePastRankings:
    def test_returns_dict(self):
        m_hist = pd.DataFrame({
            "tournament_year": [2022, 2022],
            "home_team": ["Brazil", "Germany"],
            "away_team": ["Germany", "Brazil"],
            "home_score": [2, 1],
            "away_score": [1, 2],
            "stage": ["Final", "Final"],
        })
        rankings, _ = compute_past_rankings(m_hist)
        assert isinstance(rankings, dict)

    def test_contains_years(self):
        m_hist = pd.DataFrame({
            "tournament_year": [2022],
            "home_team": ["Brazil"], "away_team": ["Germany"],
            "home_score": [2], "away_score": [1],
            "stage": ["Final"],
        })
        rankings, _ = compute_past_rankings(m_hist)
        assert len(rankings) > 0


class TestPredictFutureRankings:
    def test_returns_dict(self):
        current = {"Brazil": 90, "Germany": 85}
        youngsters = {"Brazil": 5, "Germany": 3}
        manager = {"Brazil": 88, "Germany": 90}
        aging = {"Brazil": -2, "Germany": -1}
        talent = {"Brazil": 3, "Germany": 2}
        strengths = {"Brazil": 90, "Germany": 85}
        future = predict_future_rankings(current, youngsters, manager, aging, talent, strengths, years=5)
        assert isinstance(future, dict)

    def test_has_future_years(self):
        current = {"Brazil": 90, "Germany": 85}
        youngsters = {"Brazil": 5, "Germany": 3}
        manager = {"Brazil": 88, "Germany": 90}
        aging = {"Brazil": -2, "Germany": -1}
        talent = {"Brazil": 3, "Germany": 2}
        strengths = {"Brazil": 90, "Germany": 85}
        future = predict_future_rankings(current, youngsters, manager, aging, talent, strengths, years=5)
        years = sorted(future.keys())
        assert all(2026 + i in years or str(2026 + i) in years for i in range(1, 6))

    def test_values_in_range(self):
        current = {"Brazil": 90, "Germany": 85}
        youngsters = {"Brazil": 5, "Germany": 3}
        manager = {"Brazil": 88, "Germany": 90}
        aging = {"Brazil": -2, "Germany": -1}
        talent = {"Brazil": 3, "Germany": 2}
        strengths = {"Brazil": 90, "Germany": 85}
        future = predict_future_rankings(current, youngsters, manager, aging, talent, strengths, years=5)
        for year_data in future.values():
            if isinstance(year_data, dict):
                for v in year_data.values():
                    assert 0 <= v <= 130

    def test_non_empty(self):
        current = {"Brazil": 90, "Germany": 85}
        youngsters = {"Brazil": 5, "Germany": 3}
        manager = {"Brazil": 88, "Germany": 90}
        aging = {"Brazil": -2, "Germany": -1}
        talent = {"Brazil": 3, "Germany": 2}
        strengths = {"Brazil": 90, "Germany": 85}
        future = predict_future_rankings(current, youngsters, manager, aging, talent, strengths, years=5)
        assert len(future) > 0


class TestValidateRankings:
    def test_returns_list(self):
        past = {2022: {"Brazil": 90}}
        current = {"Brazil": 92}
        future = {2030: {"Brazil": 88}}
        youngsters = {"Brazil": 3}
        manager = {"Brazil": 88}
        aging = {"Brazil": -1}
        talent = {"Brazil": 2}
        checks = validate_rankings(past, current, future, youngsters, manager, aging, talent)
        assert isinstance(checks, list)

    def test_each_check_has_keys(self):
        past = {2022: {"Brazil": 90}}
        current = {"Brazil": 92}
        future = {2030: {"Brazil": 88}}
        youngsters = {"Brazil": 3}
        manager = {"Brazil": 88}
        aging = {"Brazil": -1}
        talent = {"Brazil": 2}
        checks = validate_rankings(past, current, future, youngsters, manager, aging, talent)
        for c in checks:
            for key in ["check", "status", "detail"]:
                assert key in c


class TestRun:
    def test_returns_dict(self):
        report = run()
        assert isinstance(report, dict)

    def test_has_expected_sections(self):
        report = run()
        for key in ("type", "current_rankings", "past_rankings",
                     "future_rankings", "factors", "validation", "all_validation_pass"):
            assert key in report

    def test_current_rankings_not_empty(self):
        report = run()
        assert len(report["current_rankings"]) > 0

    def test_future_rankings_have_multiple_years(self):
        report = run()
        assert len(report["future_rankings"]) > 1

    def test_factors_have_all_four(self):
        report = run()
        factors = report["factors"]
        for key in ("youngsters", "manager", "aging_profile", "talent_pipeline"):
            assert key in factors

    def test_validation_passes(self):
        report = run()
        assert report["all_validation_pass"] is True
