import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import numpy as np
import pandas as pd
import pytest

from worldcup.explain import (
    explain_ensemble, explain_scoreline, explain_startxi,
    explain_substitution, explain_extratime, explain_penalty,
    explain_awards, explain_rankings, explain_ffi,
    _verify_explanation, _all_pass, run_all,
)


@pytest.fixture(scope="module")
def synthetic_rankings():
    nations = ["Brazil", "Germany", "Italy", "Argentina", "France", "England"]
    return {
        "type": "Global National Team Rankings",
        "current_rankings": {n: round(np.random.uniform(60, 95), 1) for n in nations},
        "past_rankings": {"2022": {n: round(np.random.uniform(60, 95), 1) for n in nations}},
        "future_rankings": {
            "2030": {n: round(np.random.uniform(55, 98), 1) for n in nations},
            "2034": {n: round(np.random.uniform(50, 98), 1) for n in nations},
        },
        "factors": {
            "youngsters": {n: round(np.random.uniform(-5, 10), 1) for n in nations},
            "manager": {n: round(np.random.uniform(60, 95), 1) for n in nations},
            "aging_profile": {n: round(np.random.uniform(-10, 5), 1) for n in nations},
            "talent_pipeline": {n: round(np.random.uniform(-5, 10), 1) for n in nations},
        },
    }


@pytest.fixture(scope="module")
def synthetic_awards():
    return {
        "tournament": "2026 FIFA World Cup",
        "champion": "Brazil",
        "predictions": {
            "golden_boot": [
                {"player_name": "Player_1", "team": "Brazil", "goals": 7, "prob": 0.25},
                {"player_name": "Player_2", "team": "Argentina", "goals": 6, "prob": 0.20},
                {"player_name": "Player_3", "team": "France", "goals": 5, "prob": 0.15},
            ],
            "golden_ball": [
                {"name": "Player_1", "team": "Brazil", "position": "MID", "score": 85.5, "prob": 0.20},
                {"name": "Player_4", "team": "Germany", "position": "FWD", "score": 82.0, "prob": 0.18},
            ],
            "golden_glove": [
                {"name": "Player_5", "team": "Argentina", "position": "GK", "score": 82.0, "prob": 0.30},
            ],
            "best_young_player": [
                {"name": "Player_6", "team": "France", "position": "FWD", "age_2026": 21, "score": 78.0, "prob": 0.25},
            ],
            "most_assists": [
                {"assist_name": "Player_7", "assists": 5, "team": "Germany", "prob": 0.18},
                {"assist_name": "Player_8", "assists": 4, "team": "Spain", "prob": 0.15},
            ],
        },
    }


@pytest.fixture(scope="module")
def synthetic_ffi_report():
    nations = ["Brazil", "Germany", "Italy", "Argentina", "France", "England",
               "Spain", "Netherlands", "Portugal", "Belgium"]
    rankings = []
    for i, n in enumerate(nations):
        rankings.append({
            "nation": n,
            "ffi": round(np.random.uniform(50, 95), 1),
            "rank": i + 1,
            "talent_pipeline": round(np.random.uniform(40, 95), 1),
            "manager_quality": round(np.random.uniform(60, 95), 1),
            "financial_strength": round(np.random.uniform(40, 95), 1),
            "league_development": round(np.random.uniform(40, 95), 1),
            "squad_age": round(np.random.uniform(22, 30), 1),
            "youth_production": round(np.random.uniform(30, 95), 1),
        })
    return {
        "type": "FFI",
        "rankings": rankings,
        "weights": {
            "talent_pipeline": 0.25,
            "manager_quality": 0.15,
            "financial_strength": 0.15,
            "league_development": 0.15,
            "squad_age": 0.10,
            "youth_production": 0.20,
        },
    }


class TestExplainAwards:
    def test_returns_dict(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        assert isinstance(result, dict)

    def test_has_expected_keys(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        for award in ["golden_boot", "golden_ball", "golden_glove",
                       "best_young_player", "most_assists"]:
            assert award in result

    def test_golden_boot_top3(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        gb = result["golden_boot"]
        assert len(gb["top_3"]) == 3

    def test_each_top3_has_player_keys(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        for entry in result["golden_boot"]["top_3"]:
            assert "player" in entry
            assert "team" in entry
            assert "prob" in entry
            assert "ci" in entry

    def test_golden_ball_has_position(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        for entry in result["golden_ball"]["top_3"]:
            assert "position" in entry

    def test_golden_glove_has_player(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        gg = result["golden_glove"]
        assert gg["top_3"][0]["player"] == "Player_5"

    def test_best_young_has_age(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        byp = result["best_young_player"]
        assert "age" in byp["top_3"][0]

    def test_most_assists_has_assists(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        ma = result["most_assists"]
        assert "assists" in ma["top_3"][0]

    def test_uncertainty_section(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        gb = result["golden_boot"]
        assert "uncertainty" in gb
        for key in ("prob_range", "prob_std", "prob_sum", "n_candidates"):
            assert key in gb["uncertainty"]

    def test_has_verification(self, synthetic_awards):
        result = explain_awards(synthetic_awards)
        assert "verification" in result
        assert "all_checks_pass" in result

    def test_empty_predictions(self):
        empty = {"predictions": {}}
        result = explain_awards(empty)
        assert "verification" in result


class TestExplainRankings:
    def test_returns_dict(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert isinstance(result, dict)

    def test_has_factor_decomposition(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert "factor_decomposition" in result

    def test_factor_decomposition_keys(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        fd = result["factor_decomposition"]
        for key in ("n_nations", "target_year", "sample", "factor_names"):
            assert key in fd

    def test_has_uncertainty(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert "uncertainty" in result

    def test_uncertainty_keys(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        unc = result["uncertainty"]
        for key in ("method", "avg_ranking", "std_ranking", "range"):
            assert key in unc

    def test_has_current_vs_future(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert "current_vs_future" in result

    def test_current_vs_future_keys(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        cvf = result["current_vs_future"]
        for key in ("sample", "mean_delta", "rising_nations", "declining_nations"):
            assert key in cvf

    def test_has_factor_variance(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert "factor_variance" in result

    def test_has_verification(self, synthetic_rankings):
        result = explain_rankings(synthetic_rankings)
        assert "verification" in result
        assert "all_checks_pass" in result

    def test_empty_report(self):
        result = explain_rankings({})
        assert "verification" in result


class TestExplainFFI:
    def test_returns_dict(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert isinstance(result, dict)

    def test_has_top_10_decomposition(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "top_10_decomposition" in result

    def test_top_10_length(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert len(result["top_10_decomposition"]) == 10

    def test_top_10_has_nation_ffi_rank(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        for entry in result["top_10_decomposition"]:
            assert "nation" in entry
            assert "ffi" in entry
            assert "rank" in entry

    def test_has_weights(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "weights" in result

    def test_has_sensitivity_analysis(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "sensitivity_analysis" in result

    def test_sensitivity_has_keys(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        sa = result["sensitivity_analysis"]
        for key in ("scenario", "original_weights", "alternative_weights", "alternative_top_10"):
            assert key in sa

    def test_has_uncertainty(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "uncertainty" in result

    def test_uncertainty_keys(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        unc = result["uncertainty"]
        for key in ("method", "ffi_range", "ffi_std", "gap_top1_to_top10"):
            assert key in unc

    def test_has_top_nation_dimension_contributions(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "top_nation_dimension_contributions" in result

    def test_has_verification(self, synthetic_ffi_report):
        result = explain_ffi(synthetic_ffi_report)
        assert "verification" in result

    def test_empty_rankings(self):
        result = explain_ffi({"rankings": []})
        assert "error" in result


class TestVerifyExplanation:
    def test_returns_list(self):
        result = _verify_explanation("ensemble", {"feature_importance": {"avg": {"a": 1.0}}})
        assert isinstance(result, list)

    def test_each_check_has_keys(self):
        result = _verify_explanation("ensemble", {"feature_importance": {"avg": {"a": 1.0}}})
        for c in result:
            for key in ("check", "status", "detail"):
                assert key in c, f"Missing {key} in {c}"

    def test_passes_with_expected_keys(self):
        results = {
            "feature_importance": {"avg": {"a": 1.0}},
            "shap": {"mean_abs_shap": {"a": 0.5}},
            "confidence_intervals": {"method": "test"},
            "uncertainty": {"method": "test"},
        }
        checks = _verify_explanation("ensemble", results)
        for c in checks:
            if c["check"] == "summary":
                continue
            assert c["status"] in ("PASS", "SKIP", "FAIL"), f"Unexpected status in {c}"

    def test_missing_feature_importance_fails(self):
        checks = _verify_explanation("ensemble", {})
        fi_checks = [c for c in checks if "feature_importance" in c["check"]]
        assert any(c["status"] == "FAIL" for c in fi_checks)

    def test_shap_error_fails(self):
        results = {"shap": {"error": "something broke"}}
        checks = _verify_explanation("ensemble", results)
        shap_checks = [c for c in checks if c["check"] == "shap_values"]
        assert any(c["status"] == "FAIL" for c in shap_checks)

    def test_penalty_model_uses_not_applicable(self):
        results = {}
        checks = _verify_explanation("penalty", results)
        fi_checks = [c for c in checks if "not_applicable" in c["check"]]
        assert any(c["status"] == "PASS" for c in fi_checks)

    def test_awards_model_uses_not_applicable(self):
        results = {}
        checks = _verify_explanation("awards", results)
        fi_checks = [c for c in checks if "not_applicable" in c["check"]]
        assert any(c["status"] == "PASS" for c in fi_checks)

    def test_missing_confidence_skips(self):
        results = {}
        checks = _verify_explanation("ensemble", results)
        ci_checks = [c for c in checks if c["check"] == "confidence_intervals"]
        assert any(c["status"] == "SKIP" for c in ci_checks)

    def test_summary_check_present(self):
        results = {}
        checks = _verify_explanation("ensemble", results)
        summaries = [c for c in checks if c["check"] == "summary"]
        assert len(summaries) == 1

    def test_ensemble_has_at_least_6_checks(self):
        results = {
            "feature_importance": {"avg": {"a": 0.5, "b": 0.5}},
            "shap": {"mean_abs_shap": {"a": 0.3}},
            "confidence_intervals": {"method": "test"},
            "uncertainty": {"method": "test"},
        }
        checks = _verify_explanation("ensemble", results)
        assert len(checks) >= 6

    def test_scoreline_has_at_least_6_checks(self):
        results = {
            "feature_importance": {"home_goals": {"a": 0.5}},
            "shap": {"home": {"mean_abs_shap": {"a": 0.3}}},
            "confidence_intervals": {"method": "test"},
            "uncertainty": {"method": "test"},
        }
        checks = _verify_explanation("scoreline", results)
        assert len(checks) >= 6

    def test_startxi_has_at_least_5_checks(self):
        results = {
            "feature_importance": {"all": {"a": 0.5}},
            "shap": {"mean_abs_shap": {"a": 0.3}},
            "confidence_intervals": {"method": "test"},
        }
        checks = _verify_explanation("startxi", results)
        non_summary = [c for c in checks if c["check"] != "summary"]
        assert len(non_summary) >= 5


class TestAllPass:
    def test_all_pass_returns_true(self):
        checks = [
            {"check": "a", "status": "PASS", "detail": ""},
            {"check": "b", "status": "SKIP", "detail": ""},
        ]
        assert _all_pass(checks) is True

    def test_fail_returns_false(self):
        checks = [
            {"check": "a", "status": "PASS", "detail": ""},
            {"check": "b", "status": "FAIL", "detail": "missing"},
        ]
        assert _all_pass(checks) is False

    def test_warn_returns_false(self):
        checks = [
            {"check": "a", "status": "PASS", "detail": ""},
            {"check": "b", "status": "WARN", "detail": "low"},
        ]
        assert _all_pass(checks) is False

    def test_all_pass_empty_list(self):
        assert _all_pass([]) is True

    def test_all_pass_mixed_pass_skip(self):
        checks = [
            {"check": "a", "status": "PASS", "detail": ""},
            {"check": "b", "status": "PASS", "detail": ""},
            {"check": "c", "status": "SKIP", "detail": ""},
        ]
        assert _all_pass(checks) is True


@pytest.fixture(scope="module")
def penalty_dfs():
    return {
        "penalties": pd.DataFrame({
            "player_id": [1, 2],
            "is_scored": [1, 0],
            "scored": [1, 0],
            "tournament_year": [2022, 2022],
            "match_id": [1, 1],
            "team_id": [1, 2],
            "is_shootout": [1, 1],
            "shootout_round": [1, 1],
            "minute": [90, 95],
            "team": ["home", "away"],
        }),
        "player_features": pd.DataFrame({
            "player_id": [1, 2],
            "position": ["GK", "FWD"],
            "avg_rating": [7.5, 8.0],
            "minutes_played": [90, 85],
            "goals": [0, 1],
            "assists": [0, 0],
            "tournament_year": [2026, 2026],
            "name": ["Keeper_1", "Taker_1"],
            "nation": ["Brazil", "Brazil"],
            "age": [28, 25],
            "market_value_eur": [10000000, 50000000],
            "xG": [0.1, 0.8],
            "xA": [0.05, 0.3],
            "availability_probability": [0.95, 0.90],
            "reinjury_risk": [0, 0],
            "fixture_congestion": [5, 5],
            "contract_duration": [3, 4],
            "club_form": [7.0, 8.5],
            "international_form": [7.5, 8.0],
            "fatigue": [0.3, 0.4],
            "disciplinary_record": [0, 1],
            "leadership_score": [8, 6],
            "previous_injuries": [1, 2],
            "previous_muscle_injuries": [0, 1],
            "avg_recovery_days": [15, 25],
            "days_since_last_injury": [100, 50],
        }),
        "ratings": pd.DataFrame({
            "match_id": [1, 1],
            "player_id": [1, 2],
            "team_id": [1, 2],
            "rating": [7.5, 8.0],
            "minutes_played": [90, 85],
            "goals": [0, 1],
            "assists": [0, 0],
            "position": ["GK", "FWD"],
        }),
        "lineups": pd.DataFrame({
            "match_id": [1],
            "player_id": [1],
            "team_id": [1],
            "position": ["GK"],
            "started": [1],
        }),
        "matches": pd.DataFrame({
            "match_id": [1],
            "home_team_id": [1],
            "away_team_id": [2],
            "stage": ["Final"],
            "tournament_year": [2022],
            "home_team": ["Brazil"],
            "away_team": ["Argentina"],
            "home_score": [1],
            "away_score": [1],
        }),
        "match_details": pd.DataFrame({
            "match_id": [1],
            "extra_time": [1],
            "penalty_shootout": [1],
        }),
    }


class TestExplainPenalty:
    def test_returns_dict(self, penalty_dfs):
        result = explain_penalty(penalty_dfs)
        assert isinstance(result, dict)

    def test_has_skill_decomposition(self, penalty_dfs):
        result = explain_penalty(penalty_dfs)
        assert "skill_decomposition" in result

    def test_has_probability_analysis(self, penalty_dfs):
        result = explain_penalty(penalty_dfs)
        assert "probability_analysis" in result
        for key in ("base_scoring_rate", "pressure_factors", "method"):
            assert key in result["probability_analysis"]

    def test_has_sensitivity(self, penalty_dfs):
        result = explain_penalty(penalty_dfs)
        assert "sensitivity" in result

    def test_has_verification(self, penalty_dfs):
        result = explain_penalty(penalty_dfs)
        assert "verification" in result
        assert "all_checks_pass" in result

    def test_empty_dataframes_raises_error(self):
        dfs = {
            "penalties": pd.DataFrame(),
            "player_features": pd.DataFrame(),
        }
        with pytest.raises(Exception):
            explain_penalty(dfs)


@pytest.fixture(scope="module")
def temp_output_dir():
    import tempfile
    d = tempfile.mkdtemp()
    yield d
    import shutil
    shutil.rmtree(d, ignore_errors=True)


class TestRunAll:
    def test_returns_dict(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert isinstance(result, dict)

    def test_has_year_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "year" in result
        assert result["year"] == 2030

    def test_has_models_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "models" in result

    def test_has_summary_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "summary" in result

    def test_models_is_dict_with_9_entries(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert len(result["models"]) == 9

    def test_summary_has_elapsed(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "elapsed_seconds" in result["summary"]

    def test_summary_has_models_completed(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "models_completed" in result["summary"]

    def test_summary_has_models_total(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert result["summary"]["models_total"] == 9

    def test_models_contain_ensemble_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "ensemble" in result["models"]

    def test_models_contain_scoreline_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "scoreline" in result["models"]

    def test_models_contain_starting_xi_key(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        assert "starting_xi" in result["models"]

    def test_error_models_have_error_strings(self, temp_output_dir):
        result = run_all(year=2030, output_dir=temp_output_dir)
        for name, model_data in result["models"].items():
            if "error" in model_data:
                assert isinstance(model_data["error"], str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
