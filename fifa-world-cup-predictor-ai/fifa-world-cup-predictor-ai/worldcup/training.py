"""
Training dataset generators for ML models.
Produces feature/label pairs for match outcome prediction,
player performance prediction, and tournament prediction.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from .metadata import TEAM_STRENGTHS

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"


def load_worldcup_data() -> dict:
    out = {}
    for name in ["matches", "lineups", "goals", "cards", "substitutions",
                  "penalties", "ratings", "formations", "match_details"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path)
            print(f"  Loaded {name}: {len(out[name])} rows")
        else:
            out[name] = pd.DataFrame()
    return out


def generate_match_outcome_dataset(dfs: dict) -> pd.DataFrame:
    matches = dfs.get("matches")
    details = dfs.get("match_details")
    if matches.empty:
        return pd.DataFrame()

    df = matches.copy()
    df["home_strength"] = df["home_team"].map(TEAM_STRENGTHS).fillna(60)
    df["away_strength"] = df["away_team"].map(TEAM_STRENGTHS).fillna(60)
    df["strength_diff"] = df["home_strength"] - df["away_strength"]
    df["is_knockout"] = df["stage"].apply(
        lambda s: 1 if any(k in str(s) for k in ["Round of 16", "Quarter", "Semi", "Final", "Third"]) else 0)
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df["draw"] = (df["home_score"] == df["away_score"]).astype(int)
    df["away_win"] = (df["home_score"] < df["away_score"]).astype(int)

    if not details.empty:
        detail_cols = [c for c in ["match_id", "extra_time", "penalty_shootout",
                                    "home_possession", "away_possession"]
                       if c in details.columns]
        if len(detail_cols) > 1:
            df = df.merge(details[detail_cols], on="match_id", how="left")

    df["decade"] = (df["tournament_year"] // 10) * 10
    features = [
        "match_id", "tournament_year", "decade", "stage",
        "home_strength", "away_strength", "strength_diff",
        "is_knockout", "total_goals", "goal_diff",
        "home_score", "away_score", "home_win", "draw", "away_win",
    ]
    if "extra_time" in df.columns:
        features.extend(["extra_time", "penalty_shootout"])

    result = df[[c for c in features if c in df.columns]].copy()
    path = DATA_DIR / "training_match_outcome.csv"
    result.to_csv(path, index=False)
    print(f"[TRAINING] Match outcome dataset: {len(result)} rows -> {path}")
    return result


def generate_player_performance_dataset(dfs: dict) -> pd.DataFrame:
    ratings = dfs.get("ratings")
    matches = dfs.get("matches")
    if ratings.empty:
        return pd.DataFrame()

    df = ratings.copy()
    if not matches.empty:
        match_info = matches[["match_id", "tournament_year", "stage",
                               "home_team", "away_team"]].copy()
        df = df.merge(match_info, on="match_id", how="left")

    df["rating_category"] = pd.cut(df["rating"],
                                    bins=[0, 6.0, 6.5, 7.0, 7.5, 8.0, 10.0],
                                    labels=["Poor", "Below Avg", "Average", "Good", "Very Good", "Excellent"])

    path = DATA_DIR / "training_player_performance.csv"
    df.to_csv(path, index=False)
    print(f"[TRAINING] Player performance dataset: {len(df)} rows -> {path}")
    return df


def generate_tournament_summary(dfs: dict) -> pd.DataFrame:
    matches = dfs.get("matches")
    if matches.empty:
        return pd.DataFrame()

    summary = matches.groupby(["tournament_year", "home_team"]).agg(
        matches_played=("match_id", "count"),
        goals_for=("home_score", "sum"),
        goals_against=("away_score", "sum"),
    ).reset_index().rename(columns={"home_team": "team"})

    away = matches.groupby(["tournament_year", "away_team"]).agg(
        matches_played_away=("match_id", "count"),
        goals_for_away=("away_score", "sum"),
        goals_against_away=("home_score", "sum"),
    ).reset_index().rename(columns={"away_team": "team"})

    summary = summary.merge(away, on=["tournament_year", "team"], how="outer")
    summary["matches_played"] = summary["matches_played"].fillna(0) + summary["matches_played_away"].fillna(0)
    summary["goals_for"] = summary["goals_for"].fillna(0) + summary["goals_for_away"].fillna(0)
    summary["goals_against"] = summary["goals_against"].fillna(0) + summary["goals_against_away"].fillna(0)
    summary = summary.drop(columns=["matches_played_away", "goals_for_away", "goals_against_away"])

    summary["strength"] = summary["team"].map(TEAM_STRENGTHS).fillna(60)
    summary["avg_goals_per_match"] = (summary["goals_for"] / summary["matches_played"]).round(2)
    summary["goal_diff"] = summary["goals_for"] - summary["goals_against"]

    path = DATA_DIR / "training_tournament_summary.csv"
    summary.to_csv(path, index=False)
    print(f"[TRAINING] Tournament summary: {len(summary)} rows -> {path}")
    return summary


def generate_all_training_datasets(data_dir: str = None):
    if data_dir:
        global DATA_DIR
        DATA_DIR = Path(data_dir)

    print("[TRAINING] Loading World Cup data...")
    dfs = load_worldcup_data()

    print("\n[TRAINING] Generating match outcome dataset...")
    match_outcome = generate_match_outcome_dataset(dfs)

    print("\n[TRAINING] Generating player performance dataset...")
    player_perf = generate_player_performance_dataset(dfs)

    print("\n[TRAINING] Generating tournament summary...")
    tourn_summary = generate_tournament_summary(dfs)

    print("\n[TRAINING] All training datasets generated.")
    return {
        "match_outcome": match_outcome,
        "player_performance": player_perf,
        "tournament_summary": tourn_summary,
    }


if __name__ == "__main__":
    generate_all_training_datasets()
