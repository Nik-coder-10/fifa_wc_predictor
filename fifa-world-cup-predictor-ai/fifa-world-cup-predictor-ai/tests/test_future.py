"""
Tests for future national team projection model.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import pandas as pd
import numpy as np
import pytest

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "worldcup")


@pytest.fixture(scope="module")
def pipeline():
    from worldcup.future import generate_youth_pipeline
    return generate_youth_pipeline()


@pytest.fixture(scope="module")
def scores():
    from worldcup.future import calculate_youth_score
    return calculate_youth_score(rebuild_pipeline=False)


@pytest.fixture(scope="module")
def projections():
    from worldcup.future import project_future_squad_strength
    return project_future_squad_strength(rebuild=False)


@pytest.fixture(scope="module")
def replacements():
    from worldcup.future import evaluate_replacement_generation
    return evaluate_replacement_generation()


class TestGenerateYouthPipeline:
    def test_returns_dataframe(self, pipeline):
        assert isinstance(pipeline, pd.DataFrame)

    def test_has_expected_columns(self, pipeline):
        expected = {"nation", "cohort", "position", "age", "current_rating", "potential_rating"}
        assert expected.issubset(pipeline.columns)

    def test_non_empty(self, pipeline):
        assert len(pipeline) > 0

    def test_all_three_cohorts(self, pipeline):
        cohorts = set(pipeline["cohort"].unique())
        assert cohorts == {"U17", "U20", "young_senior"}

    def test_no_null_values(self, pipeline):
        assert pipeline.isna().sum().sum() == 0

    def test_ratings_in_range(self, pipeline):
        assert pipeline["current_rating"].between(1, 10).all()
        assert pipeline["potential_rating"].between(1, 10).all()

    def test_potential_ge_current(self, pipeline):
        assert (pipeline["potential_rating"] >= pipeline["current_rating"]).all()

    def test_u17_rating_lt_u20(self, pipeline):
        u17 = pipeline[pipeline["cohort"] == "U17"]["current_rating"].mean()
        u20 = pipeline[pipeline["cohort"] == "U20"]["current_rating"].mean()
        assert u17 < u20, f"U17={u17:.3f} >= U20={u20:.3f}"

    def test_u20_rating_lt_young_senior(self, pipeline):
        u20 = pipeline[pipeline["cohort"] == "U20"]["current_rating"].mean()
        ys = pipeline[pipeline["cohort"] == "young_senior"]["current_rating"].mean()
        assert u20 < ys, f"U20={u20:.3f} >= YS={ys:.3f}"


class TestCalculateYouthScore:
    def test_returns_dataframe(self, scores):
        assert isinstance(scores, pd.DataFrame)

    def test_has_expected_columns(self, scores):
        expected = {"nation", "youth_score", "senior_strength",
                     "u17_avg_rating", "u20_avg_rating", "young_senior_avg_rating",
                     "u17_depth", "u20_depth", "young_senior_depth", "rank"}
        assert expected.issubset(scores.columns)

    def test_non_empty(self, scores):
        assert len(scores) > 0

    def test_scores_in_range(self, scores):
        assert scores["youth_score"].between(0, 100).all()

    def test_rank_is_sequential(self, scores):
        assert scores["rank"].tolist() == list(range(1, len(scores) + 1))

    def test_top_nations_are_strong(self, scores):
        top3 = scores.head(3)["nation"].tolist()
        assert "Brazil" in top3 or "France" in top3 or "Spain" in top3


class TestProjectFutureSquad:
    def test_returns_dataframe(self, projections):
        assert isinstance(projections, pd.DataFrame)

    def test_has_expected_columns(self, projections):
        expected = {"nation", "current_strength", "projected_4yr", "projected_8yr",
                     "change_4yr", "change_8yr", "trend", "rank"}
        assert expected.issubset(projections.columns)

    def test_non_empty(self, projections):
        assert len(projections) > 0

    def test_projections_in_range(self, projections):
        assert projections["projected_4yr"].between(0, 100).all()

    def test_trend_is_valid(self, projections):
        assert projections["trend"].isin({"rising", "declining", "stable"}).all()

    def test_rank_is_sequential(self, projections):
        assert projections["rank"].tolist() == list(range(1, len(projections) + 1))


class TestEvaluateReplacement:
    def test_returns_dataframe(self, replacements):
        assert isinstance(replacements, pd.DataFrame)

    def test_has_expected_columns(self, replacements):
        expected = {"nation", "current_senior_strength", "replacement_score",
                     "generation_gap", "young_senior_vs_senior_gap",
                     "u20_potential_vs_senior", "u17_potential_vs_senior"}
        assert expected.issubset(replacements.columns)

    def test_non_empty(self, replacements):
        assert len(replacements) > 0

    def test_replacement_score_in_range(self, replacements):
        assert replacements["replacement_score"].between(-10, 10).all()


class TestValidate:
    def test_validation_returns_dict(self):
        from worldcup.future import validate_future
        val = validate_future()
        assert isinstance(val, dict)

    def test_validation_has_checks(self):
        from worldcup.future import validate_future
        val = validate_future()
        assert len(val["passed"]) >= 5

    def test_validation_has_metrics(self):
        from worldcup.future import validate_future
        val = validate_future()
        assert "youth_total" in val.get("metrics", {})
        assert "scored_nations" in val.get("metrics", {})


class TestReport:
    def test_report_returns_dict(self):
        from worldcup.future import generate_future_report
        report = generate_future_report()
        assert isinstance(report, dict)

    def test_report_has_required_sections(self):
        from worldcup.future import generate_future_report
        report = generate_future_report()
        for key in ("cohort_summary", "position_summary", "top_10_youth_scores",
                     "top_10_rising_nations", "validation"):
            assert key in report, f"Missing key: {key}"
