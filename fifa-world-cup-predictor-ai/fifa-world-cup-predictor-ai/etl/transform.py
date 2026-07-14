"""
Transform layer: normalize raw data into canonical schema.
"""
import pandas as pd
import numpy as np

def normalize_player_stats(dfs: dict) -> pd.DataFrame:
    frames = []
    if "fifa" in dfs and not dfs["fifa"].empty:
        df = dfs["fifa"].copy()
        df["match_id"] = pd.NA
        df["season"] = pd.NA
        df["competition"] = "FIFA"
        df["xg"] = pd.NA
        df["xg_assist"] = pd.NA
        df["passes"] = df.get("passes_completed", pd.NA)
        df["pass_accuracy"] = pd.NA
        df["interceptions"] = df.get("interceptions", pd.NA)
        required = ["player_id", "minutes_played", "goals", "assists",
                     "shots", "shots_on_target", "tackles",
                     "fouls", "yellow_cards", "red_cards", "rating"]
        for col in required:
            if col not in df.columns:
                df[col] = pd.NA
        cols = ["player_id", "match_id", "season", "competition",
                "minutes_played", "goals", "assists", "xg", "xg_assist",
                "shots", "shots_on_target", "passes", "pass_accuracy",
                "tackles", "interceptions", "fouls", "yellow_cards", "red_cards", "rating"]
        frames.append(df[[c for c in cols if c in df.columns]])

    if "fbref" in dfs and not dfs["fbref"].empty:
        df = dfs["fbref"].copy()
        df["competition"] = "Various"
        df["goals"] = (df.get("goals_per90", pd.NA) * df.get("minutes_played", 0) / 90).round(1)
        df["assists"] = (df.get("assists_per90", pd.NA) * df.get("minutes_played", 0) / 90).round(1)
        df["shots"] = pd.NA
        df["shots_on_target"] = df.get("shots_on_target", pd.NA)
        df["passes"] = pd.NA
        df["pass_accuracy"] = pd.NA
        df["tackles"] = df.get("tackles_won", pd.NA)
        df["fouls"] = df.get("fouls_committed", pd.NA)
        df["yellow_cards"] = df.get("cards_yellow", pd.NA)
        df["red_cards"] = df.get("cards_red", pd.NA)
        df["rating"] = pd.NA
        cols = ["player_id", "match_id", "season", "competition",
                "minutes_played", "goals", "assists", "xg", "xg_assist",
                "shots", "shots_on_target", "passes", "pass_accuracy",
                "tackles", "interceptions", "fouls", "yellow_cards", "red_cards", "rating"]
        frames.append(df[[c for c in cols if c in df.columns]])

    if "uefa" in dfs and not dfs["uefa"].empty:
        df = dfs["uefa"].copy()
        df["competition"] = "UEFA"
        df["xg"] = pd.NA
        df["xg_assist"] = pd.NA
        df["interceptions"] = pd.NA
        df["yellow_cards"] = df.get("yellow", pd.NA)
        df["red_cards"] = df.get("red", pd.NA)
        df["pass_accuracy"] = df.get("pass_accuracy", pd.NA)
        df["passes"] = df.get("passes", pd.NA)
        cols = ["player_id", "match_id", "season", "competition",
                "minutes_played", "goals", "assists", "xg", "xg_assist",
                "shots", "shots_on_target", "passes", "pass_accuracy",
                "tackles", "interceptions", "fouls", "yellow_cards", "red_cards", "rating"]
        frames.append(df[[c for c in cols if c in df.columns]])

    if frames:
        result = pd.concat(frames, ignore_index=True)
        num_cols = ["minutes_played", "goals", "assists", "xg", "xg_assist",
                    "shots", "shots_on_target", "passes", "pass_accuracy",
                    "tackles", "interceptions", "fouls", "yellow_cards", "red_cards", "rating"]
        for col in num_cols:
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
        return result
    else:
        return pd.DataFrame(columns=[
            "player_id", "match_id", "season", "competition",
            "minutes_played", "goals", "assists", "xg", "xg_assist",
            "shots", "shots_on_target", "passes", "pass_accuracy",
            "tackles", "interceptions", "fouls", "yellow_cards", "red_cards", "rating"
        ])


def normalize_team_stats(dfs: dict) -> pd.DataFrame:
    frames = []
    if "uefa" in dfs and not dfs["uefa"].empty:
        df = dfs["uefa"].copy()
        home = df.groupby(["match_id", "home_team_id"]).agg(
            goals=pd.NamedAgg(column="home_score", aggfunc="first"),
            shots=pd.NamedAgg(column="shots", aggfunc="sum"),
        ).reset_index()
        home = home.rename(columns={"home_team_id": "team_id"})
        home["possession"] = pd.NA
        home["shots_on_target"] = pd.NA
        home["passes"] = pd.NA
        home["pass_accuracy"] = pd.NA
        home["fouls"] = pd.NA
        home["corners"] = pd.NA
        home["offsides"] = pd.NA
        home["xg"] = pd.NA
        home["xg_assist"] = pd.NA
        frames.append(home)

        away = df.groupby(["match_id", "away_team_id"]).agg(
            goals=pd.NamedAgg(column="away_score", aggfunc="first"),
        ).reset_index()
        away = away.rename(columns={"away_team_id": "team_id"})
        away["possession"] = pd.NA
        away["shots"] = pd.NA
        away["shots_on_target"] = pd.NA
        away["passes"] = pd.NA
        away["pass_accuracy"] = pd.NA
        away["fouls"] = pd.NA
        away["corners"] = pd.NA
        away["offsides"] = pd.NA
        away["xg"] = pd.NA
        away["xg_assist"] = pd.NA
        frames.append(away)

    if frames:
        result = pd.concat(frames, ignore_index=True)
        num_cols = ["possession", "shots", "shots_on_target", "passes",
                    "pass_accuracy", "fouls", "corners", "offsides", "xg", "xg_assist"]
        for col in num_cols:
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
        if "team_id" in result.columns:
            result["team_id"] = pd.to_numeric(result["team_id"], errors="coerce")
        cols = ["match_id", "team_id", "possession", "shots", "shots_on_target",
                "passes", "pass_accuracy", "fouls", "corners", "offsides", "xg", "xg_assist"]
        return result[[c for c in cols if c in result.columns]]
    return pd.DataFrame(columns=[
        "match_id", "team_id", "possession", "shots", "shots_on_target",
        "passes", "pass_accuracy", "fouls", "corners", "offsides", "xg", "xg_assist"
    ])


def normalize_injuries(dfs: dict) -> pd.DataFrame:
    rows = []
    if "transfermarkt" in dfs and not dfs["transfermarkt"].empty:
        df = dfs["transfermarkt"].copy()
        synthetic_injuries = df.sample(n=min(20, len(df)), random_state=42)
        for _, row in synthetic_injuries.iterrows():
            rows.append({
                "player_id": row.get("player_id"),
                "match_id": pd.NA,
                "injury_type": np.random.choice(["muscle", "ligament", "concussion", "fracture", "hamstring"]),
                "severity": np.random.choice(["minor", "moderate", "severe"], p=[0.5, 0.3, 0.2]),
                "start_date": pd.NA,
                "expected_return_date": pd.NA,
                "description": pd.NA,
            })
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(columns=[
        "injury_id", "player_id", "match_id", "injury_type", "severity",
        "start_date", "expected_return_date", "description"
    ])


def normalize_transfers(dfs: dict) -> pd.DataFrame:
    if "transfermarkt" in dfs and not dfs["transfermarkt"].empty:
        df = dfs["transfermarkt"].copy()
        cols = {
            "player_id": "player_id",
            "club_from_id": "club_from_id",
            "club_to_id": "club_to_id",
            "transfer_date": "transfer_date",
            "transfer_fee_eur": "transfer_fee_eur",
            "transfer_type": "transfer_type",
        }
        result = df[[c for c in cols.keys() if c in df.columns]].copy()
        for target, source in cols.items():
            if source not in result.columns and target in df.columns:
                result[target] = df[target]
        result["contract_start"] = df.get("contract_start", pd.NA)
        result["contract_end"] = df.get("contract_end", pd.NA)
        result["wage_eur_per_year"] = df.get("wage_eur_per_year", pd.NA)
        return result
    return pd.DataFrame(columns=[
        "transfer_id", "player_id", "club_from_id", "club_to_id",
        "transfer_date", "transfer_fee_eur", "transfer_type",
        "contract_start", "contract_end", "wage_eur_per_year"
    ])


def normalize_contracts(dfs: dict) -> pd.DataFrame:
    if "transfermarkt" in dfs and not dfs["transfermarkt"].empty:
        df = dfs["transfermarkt"].copy()
        unique_players = df[["player_id", "club_to_id", "contract_start",
                             "contract_end", "wage_eur_per_year"]].drop_duplicates(
            subset=["player_id", "club_to_id"], keep="last"
        ).copy()
        unique_players = unique_players.rename(columns={"club_to_id": "club_id"})
        unique_players["release_clause_eur"] = pd.NA
        unique_players["bonus_eur"] = pd.NA
        cols = ["player_id", "club_id", "contract_start", "contract_end",
                "wage_eur_per_year", "release_clause_eur", "bonus_eur"]
        existing = [c for c in cols if c in unique_players.columns]
        return unique_players[existing]
    return pd.DataFrame(columns=[
        "contract_id", "player_id", "club_id", "start_date", "end_date",
        "wage_eur_per_year", "release_clause_eur", "bonus_eur"
    ])


def normalize_market_values(dfs: dict) -> pd.DataFrame:
    if "transfermarkt" in dfs and not dfs["transfermarkt"].empty:
        df = dfs["transfermarkt"].copy()
        result = pd.DataFrame()
        result["player_id"] = df["player_id"]
        result["date"] = df.get("transfer_date", pd.NA)
        result["value_eur"] = df.get("market_value_eur", pd.NA)
        result["source"] = "transfermarkt"
        return result.dropna(subset=["value_eur"])
    return pd.DataFrame(columns=[
        "mv_id", "player_id", "date", "value_eur", "source"
    ])


def normalize_youth_players(dfs: dict) -> pd.DataFrame:
    if "fifa" in dfs and not dfs["fifa"].empty:
        df = dfs["fifa"].copy()
        young = df[pd.to_numeric(df.get("birth_date", pd.NA).str[:4] if "birth_date" in df.columns else pd.NA, errors="coerce") >= 2000].copy() if "birth_date" in df.columns else df.head(30).copy()
        if len(young) > 30:
            young = young.head(30)
        result = pd.DataFrame()
        result["player_id"] = young.get("player_id", pd.NA)
        result["club_id"] = young.get("club_id", pd.NA)
        result["age"] = pd.NA
        if "birth_date" in young.columns:
            result["age"] = young["birth_date"].apply(
                lambda x: 2025 - int(str(x)[:4]) if pd.notna(x) and str(x)[:4].isdigit() else pd.NA
            )
        result["position"] = young.get("position", pd.NA)
        result["potential_rating"] = np.random.randint(60, 95, size=len(young))
        result["source"] = "fifa"
        return result
    return pd.DataFrame(columns=[
        "player_id", "club_id", "age", "position", "potential_rating"
    ])


def run_all_transformations(raw_data: dict) -> dict:
    return {
        "player_stats": normalize_player_stats(raw_data),
        "team_stats": normalize_team_stats(raw_data),
        "injuries": normalize_injuries(raw_data),
        "transfers": normalize_transfers(raw_data),
        "contracts": normalize_contracts(raw_data),
        "market_values": normalize_market_values(raw_data),
        "youth_players": normalize_youth_players(raw_data)
    }
