"""
Tests for player development model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import pandas as pd
import numpy as np
import pytest

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "worldcup")


@pytest.fixture(scope="module")
def player_features():
    path = os.path.join(DATA_DIR, "player_features.csv")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def sample_player(player_features):
    return player_features.iloc[0].to_dict()


@pytest.fixture(scope="module")
def single_projection(sample_player):
    from worldcup.development import project_player
    return project_player(sample_player, years=10, n_simulations=30)


@pytest.fixture(scope="module")
def curves():
    from worldcup.development import build_age_curves
    return build_age_curves()


class TestBuildAgeCurves:
    def test_returns_dict(self, curves):
        assert isinstance(curves, dict)

    def test_has_all_targets(self, curves):
        expected = {"avg_rating", "minutes_played", "goals", "market_value_eur"}
        assert expected.issubset(curves.keys())

    def test_has_all_positions(self, curves):
        for target in curves:
            for pos in ["GK", "DEF", "MID", "FWD"]:
                assert pos in curves[target], f"{target} missing {pos}"

    def test_peak_ages_reasonable(self, curves):
        for target in curves:
            for pos in ["GK", "DEF", "MID", "FWD"]:
                pa = curves[target][pos]["peak_age"]
                # goals for defenders may have no meaningful peak (mostly zero)
                if target == "goals" and pos == "DEF":
                    continue
                assert 20 <= pa <= 40, f"{target} {pos} peak_age={pa}"


class TestProjectPlayer:
    def test_returns_dict(self, single_projection):
        assert isinstance(single_projection, dict)

    def test_has_required_keys(self, single_projection):
        for key in ("player_id", "position", "start_age", "projections"):
            assert key in single_projection

    def test_projections_10_years(self, single_projection):
        assert len(single_projection["projections"]) == 10

    def test_projections_have_expected_keys(self, single_projection):
        expected = {"year_offset", "age", "overall_rating_mean", "overall_rating_std",
                     "overall_rating_p10", "overall_rating_p90", "minutes_played_mean",
                     "goals_mean", "market_value_eur_mean"}
        for p in single_projection["projections"]:
            assert expected.issubset(p.keys())

    def test_rating_stays_in_range(self, single_projection):
        for p in single_projection["projections"]:
            r = p["overall_rating_mean"]
            assert 1.0 <= r <= 10.0, f"rating={r}"

    def test_market_value_non_negative(self, single_projection):
        for p in single_projection["projections"]:
            assert p["market_value_eur_mean"] >= 0

    def test_age_increases(self, single_projection):
        ages = [p["age"] for p in single_projection["projections"]]
        assert ages == sorted(ages)

    def test_year_offset_sequential(self, single_projection):
        offsets = [p["year_offset"] for p in single_projection["projections"]]
        assert offsets == list(range(1, 11))

    def test_no_nulls(self, single_projection):
        for p in single_projection["projections"]:
            for k, v in p.items():
                if isinstance(v, float):
                    assert not np.isnan(v), f"NaN at year {p['year_offset']}, key={k}"


class TestProjectAllPlayers:
    def test_returns_list(self, player_features):
        from worldcup.development import project_all_players
        results = project_all_players(sample_size=20, n_simulations=10)
        assert isinstance(results, list)

    def test_all_have_projections(self, player_features):
        from worldcup.development import project_all_players
        results = project_all_players(sample_size=20, n_simulations=10)
        for r in results:
            assert len(r["projections"]) == 10

    def test_trajectory_metrics(self, player_features):
        from worldcup.development import project_all_players, _calculate_trajectory_metrics
        results = project_all_players(sample_size=10, n_simulations=10)
        for r in results:
            metrics = _calculate_trajectory_metrics(r["projections"])
            for key in ("rating_change_10yr", "value_change_10yr", "peak_rating",
                         "peak_rating_year", "effective_career_years"):
                assert key in metrics


class TestValidate:
    def test_validation_returns_dict(self):
        from worldcup.development import validate_development
        val = validate_development()
        assert isinstance(val, dict)

    def test_validation_has_checks(self):
        from worldcup.development import validate_development
        val = validate_development()
        assert len(val["passed"]) >= 3

    def test_validation_has_metrics(self):
        from worldcup.development import validate_development
        val = validate_development()
        assert "curve_fit" in val.get("metrics", {})


class TestReport:
    def test_report_returns_dict(self):
        from worldcup.development import generate_development_report
        report = generate_development_report()
        assert isinstance(report, dict)

    def test_report_has_required_sections(self):
        from worldcup.development import generate_development_report
        report = generate_development_report()
        for key in ("age_curves", "position_summary", "validation", "sample_projections"):
            assert key in report
