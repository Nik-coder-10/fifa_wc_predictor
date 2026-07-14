"""
Shared fixtures for all test modules.
Provides synthetic data fixtures to avoid filesystem dependencies.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "etl"))

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "worldcup"


# ── Synthetic DataFrame Fixtures ──

@pytest.fixture(scope="session")
def synthetic_matches():
    np.random.seed(42)
    years = []
    for y in [1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970,
              1974, 1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006,
              2010, 2014, 2018, 2022]:
        n = 16 if y < 1950 else (52 if y >= 1982 else 32)
        years.extend([y] * n)
    n = len(years)
    teams = ["Brazil", "Germany", "Italy", "Argentina", "France", "England",
             "Spain", "Netherlands", "Uruguay", "Portugal"]
    stages = ["Group Stage"] * (n // 2) + ["Round of 16"] * (n // 4) + \
             ["Quarter-Final"] * (n // 8) + ["Semi-Final"] * (n // 16) + ["Final"] * (n // 32)
    stages = stages[:n]
    df = pd.DataFrame({
        "match_id": range(1, n + 1),
        "tournament_year": years,
        "stage": stages,
        "home_team": np.random.choice(teams, n),
        "away_team": np.random.choice(teams, n),
        "home_score": np.random.poisson(1.2, n),
        "away_score": np.random.poisson(1.0, n),
        "home_team_id": np.random.randint(1, 33, n),
        "away_team_id": np.random.randint(1, 33, n),
    })
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df["draw"] = (df["home_score"] == df["away_score"]).astype(int)
    df["away_win"] = (df["home_score"] < df["away_score"]).astype(int)
    return df


@pytest.fixture(scope="session")
def synthetic_ratings():
    np.random.seed(42)
    n = 5000
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "player_id": np.random.randint(1, 1000, n),
        "team_id": np.random.randint(1, 33, n),
        "rating": np.clip(np.random.normal(6.5, 1.2, n), 1, 10),
        "minutes_played": np.random.randint(0, 120, n),
        "goals": np.random.poisson(0.2, n),
        "assists": np.random.poisson(0.1, n),
        "position": np.random.choice(["GK", "DEF", "MID", "FWD"], n),
    })


@pytest.fixture(scope="session")
def synthetic_lineups():
    np.random.seed(42)
    n = 2000
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "player_id": np.random.randint(1, 1000, n),
        "team_id": np.random.randint(1, 33, n),
        "position": np.random.choice(["GK", "DEF", "MID", "FWD"], n),
        "started": np.random.choice([0, 1], n, p=[0.2, 0.8]),
        "jersey": np.random.randint(1, 24, n),
        "nation": np.random.choice(["Brazil", "Germany", "Italy", "Argentina"], n),
    })


@pytest.fixture(scope="session")
def synthetic_cards():
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "player_id": np.random.randint(1, 1000, n),
        "team_id": np.random.randint(1, 33, n),
        "card_type": np.random.choice(["yellow", "red", "yellow-red"], n, p=[0.7, 0.2, 0.1]),
        "minute": np.random.randint(10, 95, n),
    })


@pytest.fixture(scope="session")
def synthetic_goals():
    np.random.seed(42)
    n = 800
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "player_id": np.random.randint(1, 1000, n),
        "team_id": np.random.randint(1, 33, n),
        "minute": np.random.randint(1, 95, n),
        "goal_type": np.random.choice(["open_play", "penalty", "free_kick", "header"], n),
        "assist_player_id": np.random.randint(1, 1000, n),
    })


@pytest.fixture(scope="session")
def synthetic_substitutions():
    np.random.seed(42)
    n = 1200
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "team": np.random.choice(["home", "away"], n),
        "player_off_id": np.random.randint(1, 1000, n),
        "player_on_id": np.random.randint(1, 1000, n),
        "minute": np.random.randint(45, 90, n),
        "sub_number": np.random.randint(1, 4, n),
    })


@pytest.fixture(scope="session")
def synthetic_penalties():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "player_id": np.random.randint(1, 1000, n),
        "team_id": np.random.randint(1, 33, n),
        "is_scored": np.random.choice([0, 1], n, p=[0.25, 0.75]),
        "minute": np.random.randint(1, 95, n),
        "is_shootout": np.random.choice([0, 1], n, p=[0.6, 0.4]),
        "shootout_round": np.random.randint(1, 6, n),
    })


@pytest.fixture(scope="session")
def synthetic_formations():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "match_id": np.random.randint(1, 857, n),
        "team_id": np.random.randint(1, 33, n),
        "formation": np.random.choice(["4-3-3", "4-4-2", "3-5-2", "4-2-3-1", "5-3-2"], n),
        "tactic": np.random.choice(["Standard", "Attacking", "Defensive", "Counter"], n),
    })


@pytest.fixture(scope="session")
def synthetic_match_details():
    np.random.seed(42)
    n = 856
    return pd.DataFrame({
        "match_id": range(1, n + 1),
        "extra_time": np.random.choice([0, 1], n, p=[0.78, 0.22]),
        "penalty_shootout": np.random.choice([0, 1], n, p=[0.92, 0.08]),
        "home_possession": np.random.uniform(40, 65, n),
        "away_possession": 100 - np.random.uniform(40, 65, n),
        "home_formation": np.random.choice(["4-3-3", "4-4-2", "3-5-2", "4-2-3-1"], n),
        "away_formation": np.random.choice(["4-3-3", "4-4-2", "3-5-2", "4-2-3-1"], n),
        "home_tactics": np.random.choice(["Standard", "Attacking", "Defensive"], n),
        "away_tactics": np.random.choice(["Standard", "Attacking", "Defensive"], n),
    })


@pytest.fixture(scope="session")
def synthetic_player_features():
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "player_id": range(1, n + 1),
        "player_name": [f"Player_{i}" for i in range(1, n + 1)],
        "nation": np.random.choice(["Brazil", "Germany", "Italy", "Argentina", "France", "England"], n),
        "position": np.random.choice(["GK", "DEF", "MID", "FWD"], n),
        "age": np.random.randint(18, 38, n),
        "avg_rating": np.clip(np.random.normal(6.5, 1.0, n), 1, 10),
        "minutes_played": np.random.randint(0, 600, n),
        "goals": np.random.poisson(1, n),
        "assists": np.random.poisson(0.5, n),
        "xG": np.random.exponential(0.5, n),
        "xA": np.random.exponential(0.3, n),
        "market_value_eur": np.random.uniform(100000, 100000000, n),
        "previous_injuries": np.random.poisson(2, n),
        "previous_muscle_injuries": np.random.poisson(1, n),
        "avg_recovery_days": np.random.exponential(20, n),
        "days_since_last_injury": np.random.exponential(100, n),
        "availability_probability": np.random.uniform(0.6, 1.0, n),
        "reinjury_risk": np.random.choice([0, 1], n, p=[0.8, 0.2]),
        "fixture_congestion": np.random.uniform(3, 8, n),
        "contract_duration": np.random.randint(1, 5, n),
        "club_form": np.random.uniform(5, 10, n),
        "international_form": np.random.uniform(5, 10, n),
        "fatigue": np.random.uniform(0, 1, n),
        "disciplinary_record": np.random.poisson(1, n),
        "leadership_score": np.random.uniform(1, 10, n),
    })


@pytest.fixture(scope="session")
def synthetic_injury_events():
    np.random.seed(42)
    n = 300
    return pd.DataFrame({
        "player_id": np.random.randint(1, 200, n),
        "tournament_year": np.random.choice([2018, 2022, 2026], n),
        "match_id": np.random.randint(1, 857, n),
        "injury_type": np.random.choice(
            ["muscle", "hamstring", "ligament", "concussion", "fracture", "ankle_sprain"], n),
        "severity": np.random.choice(["minor", "moderate", "severe"], n, p=[0.5, 0.3, 0.2]),
        "recovery_days": np.random.randint(3, 120, n),
        "is_muscle_injury": np.random.choice([0, 1], n, p=[0.4, 0.6]),
        "recovery_complete_before_end": np.random.choice([0, 1], n, p=[0.2, 0.8]),
        "nation": np.random.choice(["Brazil", "Germany", "Italy", "Argentina"], n),
        "jersey": np.random.randint(1, 24, n),
        "position": np.random.choice(["GK", "DEF", "MID", "FWD"], n),
    })


@pytest.fixture(scope="session")
def synthetic_injury_features():
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "player_id": range(1, n + 1),
        "tournament_year": np.random.choice([2018, 2022, 2026], n),
        "age": np.random.randint(18, 38, n),
        "minutes_played": np.random.randint(0, 600, n),
        "previous_injuries": np.random.poisson(2, n),
        "previous_muscle_injuries": np.random.poisson(1, n),
        "avg_recovery_days": np.random.exponential(20, n),
        "days_since_last_injury": np.random.exponential(100, n),
        "availability_probability": np.random.uniform(0.6, 1.0, n),
        "reinjury_risk": np.random.choice([0, 1], n, p=[0.8, 0.2]),
        "fixture_congestion": np.random.uniform(3, 8, n),
    })


@pytest.fixture(scope="session")
def synthetic_venue_features():
    np.random.seed(42)
    n = 856
    years = [1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970,
             1974, 1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006,
             2010, 2014, 2018, 2022]
    return pd.DataFrame({
        "match_id": range(1, n + 1),
        "tournament_year": [years[i % len(years)] for i in range(n)],
        "home_team": np.random.choice(["Brazil", "Germany", "Italy", "Argentina"], n),
        "away_team": np.random.choice(["France", "England", "Spain", "Netherlands"], n),
        "home_continent_advantage": np.random.uniform(-5, 10, n),
        "temperature": np.random.uniform(10, 35, n),
        "humidity": np.random.uniform(30, 90, n),
        "travel_fatigue": np.random.uniform(0, 5, n),
        "altitude": np.random.uniform(0, 2800, n),
        "stadium_size": np.random.randint(30000, 100000, n),
        "crowd_capacity": np.random.uniform(0.6, 1.0, n),
        "venue_influence_score": np.random.uniform(-3, 3, n),
    })


@pytest.fixture(scope="session")
def synthetic_youth_scores():
    np.random.seed(42)
    nations = ["Brazil", "Germany", "Italy", "Argentina", "France", "England",
               "Spain", "Netherlands", "Portugal", "Belgium"]
    n = len(nations)
    return pd.DataFrame({
        "nation": nations,
        "youth_score": np.random.uniform(30, 95, n),
        "senior_strength": np.random.uniform(60, 95, n),
        "u17_avg_rating": np.random.uniform(5, 8, n),
        "u20_avg_rating": np.random.uniform(6, 8.5, n),
        "young_senior_avg_rating": np.random.uniform(6.5, 9, n),
        "u17_depth": np.random.randint(5, 20, n),
        "u20_depth": np.random.randint(5, 20, n),
        "young_senior_depth": np.random.randint(3, 15, n),
        "rank": range(1, n + 1),
    })


@pytest.fixture(scope="session")
def synthetic_ffi_data():
    np.random.seed(42)
    nations = ["Brazil", "Germany", "Italy", "Argentina", "France", "England",
               "Spain", "Netherlands", "Portugal", "Belgium"]
    n = len(nations)
    return pd.DataFrame({
        "nation": nations,
        "ffi": np.random.uniform(50, 95, n),
        "rank": range(1, n + 1),
        "talent_pipeline": np.random.uniform(40, 95, n),
        "talent_pipeline_rank": range(1, n + 1),
        "manager_quality": np.random.uniform(60, 95, n),
        "manager_quality_rank": range(1, n + 1),
        "financial_strength": np.random.uniform(40, 95, n),
        "financial_strength_rank": range(1, n + 1),
        "league_development": np.random.uniform(40, 95, n),
        "league_development_rank": range(1, n + 1),
        "squad_age": np.random.uniform(22, 30, n),
        "squad_age_rank": range(1, n + 1),
        "youth_production": np.random.uniform(30, 95, n),
        "youth_production_rank": range(1, n + 1),
    }).set_index("nation")


@pytest.fixture(scope="session")
def synthetic_rankings_report():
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
        "trajectories": {
            "improved_most": {"Brazil": 5.2, "France": 3.1},
            "declined_most": {"Germany": -4.3, "Italy": -2.1},
        },
        "validation": [{"check": "has_current", "status": "PASS",
                         "detail": "Current rankings present"}],
        "all_validation_pass": True,
    }


@pytest.fixture(scope="session")
def synthetic_awards_report():
    return {
        "tournament": "2026 FIFA World Cup",
        "champion": "Brazil",
        "predictions": {
            "golden_boot": [
                {"player_name": "Player_1", "team": "Brazil", "goals": 7, "prob": 0.25}
            ],
            "golden_ball": [
                {"name": "Player_1", "team": "Brazil", "position": "MID",
                 "score": 85.5, "prob": 0.20}
            ],
            "golden_glove": [
                {"name": "Player_2", "team": "Argentina", "position": "GK",
                 "score": 82.0, "prob": 0.30}
            ],
            "best_young_player": [
                {"name": "Player_3", "team": "France", "position": "FWD",
                 "age_2026": 21, "score": 78.0, "prob": 0.25}
            ],
            "most_assists": [
                {"assist_name": "Player_4", "assists": 5, "team": "Germany", "prob": 0.18}
            ],
        },
        "validation": [
            {"award": "golden_boot", "status": "PASS", "n_candidates": 5,
             "prob_sum": 1.0, "top_player": "Player_1", "top_prob": 0.25},
        ],
        "all_validation_pass": True,
    }


@pytest.fixture(scope="session", autouse=True)
def _ensure_venue_features():
    """Ensure venue_features.csv has venue_influence_score column."""
    vpath = DATA_DIR / "venue_features.csv"
    if vpath.exists():
        df = pd.read_csv(vpath)
        if "venue_influence_score" not in df.columns:
            from venue import compute_venue_influence_score
            compute_venue_influence_score()


@pytest.fixture(scope="session")
def real_data_matches():
    """Read actual match data for tests that need real data."""
    path = DATA_DIR / "matches.csv"
    if path.exists():
        return pd.read_csv(path)
    return None
