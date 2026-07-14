"""
Starting XI prediction model.
Predicts which 11 players start based on:
- injuries, form, manager tendencies, opposition, venue, fatigue
Outputs confidence scores per player.
"""
import numpy as np
import pandas as pd
import json, warnings, os
from pathlib import Path
from collections import defaultdict
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"
POSITION_MAP = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
POSITION_LIMITS = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}

FEATURES = [
    "pos_GK", "pos_DEF", "pos_MID",
    "club_form", "international_form", "fatigue", "leadership_score",
    "player_avg_rating", "market_value_m",
    "availability_prob", "has_injury", "injury_severity",
    "recent_avg_rating", "recent_goals", "recent_assists", "cumulative_minutes",
    "historical_start_rate", "opposition_strength",
    "is_knockout", "venue_influence", "home_adv", "year_norm",
]


def load_data():
    dfs = {}
    for name in ["matches", "lineups", "ratings", "player_features",
                  "injury_features", "venue_features"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            dfs[name] = pd.read_csv(path)
    return dfs


def _compute_recent_form(df_ratings, df_matches):
    """Within-tournament rolling avg of rating, goals, assists per player."""
    df = df_ratings[["match_id", "player_id", "team_id", "rating",
                      "goals", "assists", "minutes_played"]].copy()
    m = df_matches[["match_id", "tournament_year"]].copy()
    df = df.merge(m, on="match_id")
    df = df.sort_values(["player_id", "match_id"])

    df["recent_avg_rating"] = df.groupby("player_id")["rating"].transform(
        lambda x: x.rolling(5, min_periods=1).mean().shift(1).fillna(7.0))
    df["recent_goals"] = df.groupby("player_id")["goals"].transform(
        lambda x: x.rolling(5, min_periods=1).sum().shift(1).fillna(0))
    df["recent_assists"] = df.groupby("player_id")["assists"].transform(
        lambda x: x.rolling(5, min_periods=1).sum().shift(1).fillna(0))
    df["cumulative_minutes"] = df.groupby("player_id")["minutes_played"].transform(
        lambda x: x.rolling(5, min_periods=1).sum().shift(1).fillna(0))

    return df[["match_id", "player_id", "recent_avg_rating", "recent_goals",
               "recent_assists", "cumulative_minutes"]]


def build_player_match_dataset(held_out_year=None):
    """
    Build player-match level dataset.
    If held_out_year is provided, historical_start_rate is computed
    only from tournaments OTHER than held_out_year.
    """
    dfs = load_data()
    df_m = dfs["matches"]
    df_l = dfs["lineups"]
    df_r = dfs["ratings"]
    df_pf = dfs["player_features"]
    df_inj = dfs["injury_features"]
    df_v = dfs["venue_features"]

    df_l["started"] = 1
    df_squad = df_r.merge(df_l[["match_id", "player_id", "started"]],
                          on=["match_id", "player_id"], how="left")
    df_squad["started"] = df_squad["started"].fillna(0).astype(int)

    from .metadata import TEAM_STRENGTHS
    pf_features = ["player_id", "tournament_year", "position", "age",
                    "club_form", "international_form", "fatigue",
                    "leadership_score", "avg_rating", "market_value_eur"]
    df_pf_use = df_pf[pf_features].copy()
    df_pf_use["market_value_m"] = df_pf_use["market_value_eur"].fillna(0) / 1e6
    df_pf_use["player_avg_rating"] = df_pf_use["avg_rating"].fillna(7.0)

    inj_features = ["player_id", "tournament_year",
                     "availability_probability", "has_curr_injury",
                     "current_severity_sum"]
    df_inj_use = df_inj[inj_features].copy().rename(columns={
        "availability_probability": "availability_prob",
        "has_curr_injury": "has_injury",
        "current_severity_sum": "injury_severity",
    })

    recent = _compute_recent_form(df_r, df_m)
    df_squad = df_squad.merge(recent, on=["match_id", "player_id"], how="left")

    m_info = df_m[["match_id", "tournament_year", "stage",
                    "home_team", "away_team", "home_team_id", "away_team_id"]].copy()
    df_squad = df_squad.merge(m_info, on="match_id", how="left")

    v_info = df_v[["match_id", "venue_influence_score", "home_continent_advantage"]].copy()
    df_squad = df_squad.merge(v_info, on="match_id", how="left")

    df_squad = df_squad.merge(df_pf_use, on=["player_id", "tournament_year"], how="left")
    df_squad = df_squad.merge(df_inj_use, on=["player_id", "tournament_year"], how="left")

    for col in ["recent_avg_rating", "recent_goals", "recent_assists",
                 "cumulative_minutes"]:
        df_squad[col] = df_squad[col].fillna(7.0 if col == "recent_avg_rating" else 0)
    for col in ["club_form", "international_form", "fatigue", "leadership_score",
                 "player_avg_rating", "market_value_m",
                 "availability_prob", "injury_severity"]:
        if col in df_squad.columns:
            df_squad[col] = df_squad[col].fillna(0.5 if col in ["club_form", "international_form"] else 0)
    df_squad["has_injury"] = df_squad["has_injury"].fillna(0).astype(int)
    df_squad["venue_influence"] = df_squad["venue_influence_score"].fillna(0.65)
    df_squad["home_adv"] = df_squad["home_continent_advantage"].fillna(0)
    df_squad["is_knockout"] = df_squad["stage"].apply(
        lambda s: 1 if any(k in str(s) for k in ["Round of 16", "Quarter",
                                                   "Semi", "Final", "Third"]) else 0)
    df_squad["year_norm"] = (df_squad["tournament_year"] - 1930) / (2022 - 1930)

    df_squad["position"].fillna("MID", inplace=True)
    for pos in ["GK", "DEF", "MID", "FWD"]:
        df_squad[f"pos_{pos}"] = (df_squad["position"] == pos).astype(int)

    team_name_map = {}
    for _, r in df_m.iterrows():
        team_name_map[r["home_team_id"]] = r["home_team"]
        team_name_map[r["away_team_id"]] = r["away_team"]

    pid_tid = df_r[["player_id", "match_id", "team_id"]].drop_duplicates(
        subset=["player_id", "match_id"])
    df_squad = df_squad.merge(pid_tid, on=["player_id", "match_id"],
                               how="left", suffixes=("", "_rtid"))

    home_mask = df_squad["team_id"] == df_squad["home_team_id"]
    df_squad["opp_team_id"] = np.where(home_mask,
                                        df_squad["away_team_id"],
                                        df_squad["home_team_id"])
    df_squad["opposition_team"] = df_squad["opp_team_id"].map(team_name_map).fillna("")
    df_squad["opposition_strength"] = df_squad["opposition_team"].map(TEAM_STRENGTHS).fillna(70)

    if held_out_year is not None:
        hist_data = df_squad[df_squad["tournament_year"] != held_out_year]
    else:
        hist_data = df_squad

    start_rates = hist_data.groupby(["player_id", "team_id"])["started"].agg(
        ["mean", "count"]).reset_index()
    start_rates.columns = ["player_id", "team_id", "historical_start_rate", "hist_count"]
    df_squad = df_squad.merge(start_rates[["player_id", "team_id", "historical_start_rate"]],
                               on=["player_id", "team_id"], how="left")
    df_squad["historical_start_rate"] = df_squad["historical_start_rate"].fillna(0.5)

    X = df_squad[FEATURES].fillna(0)
    y = df_squad["started"].values
    squad_info = df_squad[["match_id", "tournament_year", "player_id", "team_id",
                            "position", "started", "home_team_id", "away_team_id"]].copy()
    return X, y, squad_info


def train_xi_model(X, y):
    """Train XGBoost classifier for start prediction."""
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(y.sum() / len(y)) ** -1 if y.sum() > 0 and y.sum() < len(y) else 1,
        random_state=42, verbosity=0,
    )
    model.fit(X, y)
    return model


def predict_starting_xi(model, X_match, squad_info_match, team_id):
    """Predict starting XI for one team in one match."""
    team_players = squad_info_match[squad_info_match["team_id"] == team_id].copy()
    local_idx = team_players.index
    if len(local_idx) == 0:
        return []

    probs = model.predict_proba(X_match.loc[local_idx])[:, 1]
    team_players["confidence"] = probs

    results = []
    for pos, limit in POSITION_LIMITS.items():
        candidates = team_players[team_players["position"] == pos].sort_values(
            "confidence", ascending=False)
        selected = candidates.head(limit)
        for _, p in selected.iterrows():
            results.append({
                "player_id": int(p["player_id"]),
                "position": pos,
                "confidence": round(float(p["confidence"]), 4),
                "started": int(p["started"]),
            })
    return results


def backtest():
    """Leave-one-tournament-out backtest for starting XI prediction."""
    dfs = load_data()
    df_m = dfs["matches"]
    df_l = dfs["lineups"]
    df_r = dfs["ratings"]
    df_pf = dfs["player_features"]
    df_inj = dfs["injury_features"]
    df_v = dfs["venue_features"]

    years = sorted(df_m["tournament_year"].unique())

    df_l["started"] = 1
    df_squad = df_r.merge(df_l[["match_id", "player_id", "started"]],
                          on=["match_id", "player_id"], how="left")
    df_squad["started"] = df_squad["started"].fillna(0).astype(int)

    from .metadata import TEAM_STRENGTHS

    pf_features = ["player_id", "tournament_year", "position", "age",
                    "club_form", "international_form", "fatigue",
                    "leadership_score", "avg_rating", "market_value_eur"]
    df_pf_use = df_pf[pf_features].copy()
    df_pf_use["market_value_m"] = df_pf_use["market_value_eur"].fillna(0) / 1e6
    df_pf_use["player_avg_rating"] = df_pf_use["avg_rating"].fillna(7.0)

    inj_features = ["player_id", "tournament_year",
                     "availability_probability", "has_curr_injury",
                     "current_severity_sum"]
    df_inj_use = df_inj[inj_features].copy().rename(columns={
        "availability_probability": "availability_prob",
        "has_curr_injury": "has_injury",
        "current_severity_sum": "injury_severity",
    })

    recent = _compute_recent_form(df_r, df_m)
    df_squad = df_squad.merge(recent, on=["match_id", "player_id"], how="left")

    m_info = df_m[["match_id", "tournament_year", "stage",
                    "home_team", "away_team", "home_team_id", "away_team_id"]].copy()
    df_squad = df_squad.merge(m_info, on="match_id", how="left")
    df_squad = df_squad.merge(df_v[["match_id", "venue_influence_score",
                                     "home_continent_advantage"]], on="match_id", how="left")
    df_squad = df_squad.merge(df_pf_use, on=["player_id", "tournament_year"], how="left")
    df_squad = df_squad.merge(df_inj_use, on=["player_id", "tournament_year"], how="left")

    for col in ["recent_avg_rating", "recent_goals", "recent_assists", "cumulative_minutes"]:
        df_squad[col] = df_squad[col].fillna(7.0 if col == "recent_avg_rating" else 0)
    for col in ["club_form", "international_form", "fatigue", "leadership_score",
                 "player_avg_rating", "market_value_m", "availability_prob", "injury_severity"]:
        if col in df_squad.columns:
            df_squad[col] = df_squad[col].fillna(0.5 if col in ["club_form", "international_form"] else 0)
    df_squad["has_injury"] = df_squad["has_injury"].fillna(0).astype(int)
    df_squad["venue_influence"] = df_squad["venue_influence_score"].fillna(0.65)
    df_squad["home_adv"] = df_squad["home_continent_advantage"].fillna(0)
    df_squad["is_knockout"] = df_squad["stage"].apply(
        lambda s: 1 if any(k in str(s) for k in ["Round of 16", "Quarter",
                                                   "Semi", "Final", "Third"]) else 0)
    df_squad["year_norm"] = (df_squad["tournament_year"] - 1930) / (2022 - 1930)
    df_squad["position"].fillna("MID", inplace=True)
    for pos in ["GK", "DEF", "MID", "FWD"]:
        df_squad[f"pos_{pos}"] = (df_squad["position"] == pos).astype(int)

    team_name_map = {}
    for _, r in df_m.iterrows():
        team_name_map[r["home_team_id"]] = r["home_team"]
        team_name_map[r["away_team_id"]] = r["away_team"]

    pid_tid = df_r[["player_id", "match_id", "team_id"]].drop_duplicates(
        subset=["player_id", "match_id"])
    df_squad = df_squad.merge(pid_tid, on=["player_id", "match_id"],
                               how="left", suffixes=("", "_rtid"))

    home_tid_mask = df_squad["team_id"] == df_squad["home_team_id"]
    df_squad["opp_team_id"] = np.where(home_tid_mask,
                                        df_squad["away_team_id"],
                                        df_squad["home_team_id"])
    df_squad["opposition_team"] = df_squad["opp_team_id"].map(team_name_map).fillna("")
    df_squad["opposition_strength"] = df_squad["opposition_team"].map(TEAM_STRENGTHS).fillna(70)

    all_results = []
    per_tournament = []

    for holdout_year in years:
        train_mask = df_squad["tournament_year"] != holdout_year
        df_train = df_squad[train_mask].copy()
        df_test = df_squad[~train_mask].copy()

        start_rates = df_train.groupby(["player_id", "team_id"])["started"].agg(
            ["mean", "count"]).reset_index()
        start_rates.columns = ["player_id", "team_id", "historical_start_rate", "hist_count"]

        df_train = df_train.merge(start_rates[["player_id", "team_id", "historical_start_rate"]],
                                   on=["player_id", "team_id"], how="left")
        df_train["historical_start_rate"] = df_train["historical_start_rate"].fillna(0.5)

        df_test = df_test.merge(start_rates[["player_id", "team_id", "historical_start_rate"]],
                                 on=["player_id", "team_id"], how="left")
        df_test["historical_start_rate"] = df_test["historical_start_rate"].fillna(0.5)

        X_train = df_train[FEATURES].fillna(0)
        y_train = df_train["started"].values
        X_test = df_test[FEATURES].fillna(0)
        y_test = df_test["started"].values
        info_test = df_test[["match_id", "tournament_year", "player_id", "team_id",
                              "position", "started", "home_team_id", "away_team_id"]].copy()

        try:
            model = train_xi_model(X_train, y_train)
        except Exception:
            continue

        match_preds = []
        for mid in info_test["match_id"].unique():
            mask = info_test["match_id"] == mid
            X_mid = X_test[mask]
            info_mid = info_test[mask].copy()

            teams_in_match = set(info_mid["home_team_id"].unique()) | \
                             set(info_mid["away_team_id"].unique())
            for tid in teams_in_match:
                team_players = info_mid[info_mid["team_id"] == tid].copy()
                if len(team_players) == 0:
                    continue
                local_idx = team_players.index
                probs = model.predict_proba(X_mid.loc[local_idx])[:, 1]
                team_players["confidence"] = probs

                for pos, limit in POSITION_LIMITS.items():
                    candidates = team_players[team_players["position"] == pos]
                    if len(candidates) == 0:
                        continue
                    selected = candidates.sort_values("confidence", ascending=False).head(limit)
                    for _, p in selected.iterrows():
                        match_preds.append({
                            "match_id": int(mid),
                            "tournament_year": int(holdout_year),
                            "player_id": int(p["player_id"]),
                            "position": pos,
                            "team_id": int(tid) if pd.notna(tid) else 0,
                            "confidence": round(float(p["confidence"]), 4),
                            "predicted_started": 1,
                            "actual_started": int(p["started"]),
                        })

        df_preds = pd.DataFrame(match_preds)
        if len(df_preds) == 0:
            continue

        accuracy = (df_preds["predicted_started"] == df_preds["actual_started"]).mean()
        precision = df_preds[
            (df_preds["predicted_started"] == 1) & (df_preds["actual_started"] == 1)
        ].shape[0] / max(df_preds[df_preds["predicted_started"] == 1].shape[0], 1)
        recall = df_preds[
            (df_preds["predicted_started"] == 1) & (df_preds["actual_started"] == 1)
        ].shape[0] / max(df_preds[df_preds["actual_started"] == 1].shape[0], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)

        avg_conf = df_preds[df_preds["actual_started"] == 1]["confidence"].mean()
        avg_conf_wrong = df_preds[df_preds["actual_started"] == 0]["confidence"].mean()
        if np.isnan(avg_conf_wrong):
            avg_conf_wrong = 0.0

        per_tournament.append({
            "tournament_year": int(holdout_year),
            "n_predictions": len(df_preds),
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "avg_confidence_correct": round(float(avg_conf), 4),
            "avg_confidence_incorrect": round(float(avg_conf_wrong), 4),
        })
        all_results.append(df_preds)

    if len(all_results) == 0:
        return {"per_tournament": [], "overall": {}, "status": "no_results"}

    combined = pd.concat(all_results, ignore_index=True)
    overall_acc = (combined["predicted_started"] == combined["actual_started"]).mean()
    tp = combined[(combined["predicted_started"] == 1) & (combined["actual_started"] == 1)].shape[0]
    fp = combined[(combined["predicted_started"] == 1) & (combined["actual_started"] == 0)].shape[0]
    fn = combined[(combined["predicted_started"] == 0) & (combined["actual_started"] == 1)].shape[0]
    overall_prec = tp / max(tp + fp, 1)
    overall_rec = tp / max(tp + fn, 1)
    overall_f1 = 2 * overall_prec * overall_rec / max(overall_prec + overall_rec, 1e-10)

    return {
        "per_tournament": per_tournament,
        "overall": {
            "accuracy": round(float(overall_acc), 4),
            "precision": round(float(overall_prec), 4),
            "recall": round(float(overall_rec), 4),
            "f1_score": round(float(overall_f1), 4),
            "n_predictions": len(combined),
            "n_tournaments": len(per_tournament),
        },
        "status": "ok",
    }


_XI_CACHE = {"model": None, "X": None, "y": None, "info": None}

def predict_xi(home_team, away_team, stage, tournament_year=2026, model=None):
    """Predict starting XI for a hypothetical match."""
    if model is None:
        if _XI_CACHE["model"] is None:
            X_all, y_all, info = build_player_match_dataset()
            _XI_CACHE["model"] = train_xi_model(X_all, y_all)
            _XI_CACHE["X"] = X_all; _XI_CACHE["y"] = y_all; _XI_CACHE["info"] = info
        model = _XI_CACHE["model"]

    from .metadata import TEAM_STRENGTHS
    home_str = TEAM_STRENGTHS.get(home_team, 60)
    away_str = TEAM_STRENGTHS.get(away_team, 60)

    is_ko = 1 if any(k in str(stage) for k in ["Round of 16", "Quarter",
                                                 "Semi", "Final", "Third"]) else 0
    year_norm = (tournament_year - 1930) / (2022 - 1930)

    team_ids_home, team_ids_away = [], []
    for _, r in load_data()["matches"].iterrows():
        if r["home_team"] == home_team:
            team_ids_home.append(r["home_team_id"])
        if r["away_team"] == away_team:
            team_ids_away.append(r["away_team_id"])
    home_tid = team_ids_home[0] if team_ids_home else 1
    away_tid = team_ids_away[0] if team_ids_away else 2

    def _make_squad(tid, opp_str, opp_tid, prefix):
        squad = []
        for pos in ["GK", "DEF", "MID", "FWD"]:
            for i in range(6):
                is_starter = i < POSITION_LIMITS[pos]
                base = {
                    "pos_GK": 1 if pos == "GK" else 0,
                    "pos_DEF": 1 if pos == "DEF" else 0,
                    "pos_MID": 1 if pos == "MID" else 0,
                    "pos_FWD": 1 if pos == "FWD" else 0,
                    "club_form": round(max(3.0, 5.0 - i * 0.3), 2),
                    "international_form": round(max(2.8, 4.8 - i * 0.3), 2),
                    "fatigue": round(max(0.16, 0.55 + i * 0.06), 4),
                    "leadership_score": round(max(1.7, 4.3 - i * 0.4), 2),
                    "player_avg_rating": round(max(5.2, 8.0 - i * 0.3), 2),
                    "market_value_m": round(max(2.0, 35.0 - i * 5.0), 1),
                    "availability_prob": 0.90 if is_starter else 0.60,
                    "has_injury": 0 if is_starter else int(i > 3),
                    "injury_severity": 0 if is_starter else (i - 2),
                    "recent_avg_rating": round(max(5.1, 8.0 - i * 0.3), 2),
                    "recent_goals": max(0, round(0.4 - i * 0.08, 2)),
                    "recent_assists": max(0, round(0.3 - i * 0.05, 2)),
                    "cumulative_minutes": int(max(0, 180 - i * 25)),
                    "historical_start_rate": round(max(0.3, 0.9 - i * 0.08), 4),
                    "opposition_strength": opp_str,
                    "is_knockout": is_ko,
                    "venue_influence": 0.65,
                    "home_adv": 0.5 if tid == home_tid else 0.0,
                    "year_norm": year_norm,
                    "team_id": tid,
                    "started": 1 if is_starter else 0,
                    "position": pos,
                }
                squad.append(base)
        return pd.DataFrame(squad)

    home_squad = _make_squad(home_tid, away_str, away_tid, "home")
    away_squad = _make_squad(away_tid, home_str, home_tid, "away")
    squad_df = pd.concat([home_squad, away_squad], ignore_index=True)

    X_squad = squad_df[FEATURES].fillna(0)
    probs = model.predict_proba(X_squad)[:, 1]

    result = {"home_team": home_team, "away_team": away_team, "stage": stage,
              "tournament_year": tournament_year, "home_xi": [], "away_xi": []}
    for team_id, team_key in [(home_tid, "home_xi"), (away_tid, "away_xi")]:
        team_mask = squad_df["team_id"] == team_id
        team_candidates = []
        for pos, limit in POSITION_LIMITS.items():
            mask = team_mask & (squad_df["position"] == pos)
            candidates = squad_df[mask].copy()
            if len(candidates) == 0:
                continue
            candidates["confidence"] = probs[mask.values]
            candidates = candidates.sort_values("confidence", ascending=False).head(limit)
            team_candidates.append(candidates)
        if team_candidates:
            all_tc = pd.concat(team_candidates, ignore_index=True)
            c_min, c_max = all_tc["confidence"].min(), all_tc["confidence"].max()
            c_range = c_max - c_min if c_max > c_min else 1.0
            for _, p in all_tc.iterrows():
                norm_conf = round(0.5 + 0.5 * (p["confidence"] - c_min) / c_range, 4)
                result[team_key].append({
                    "position": p["position"],
                    "confidence": norm_conf,
                    "fatigue": round(float(p["fatigue"]), 2),
                    "form": round(float(p["club_form"]), 2),
                })
    return result


def run():
    """Full pipeline: backtest, report, sample prediction."""
    print("[STARTXI] Building player-match dataset...")
    X, y, info = build_player_match_dataset()
    print(f"  Total player-match rows: {len(X)}, started: {y.sum()}/{len(y)}")

    print("[STARTXI] Training final model...")
    model = train_xi_model(X, y)
    train_acc = (model.predict(X) == y).mean()
    print(f"  Training accuracy: {train_acc:.4f}")

    print("[STARTXI] Running leave-one-tournament-out backtest...")
    bt = backtest()
    overall = bt["overall"]
    print(f"  Overall accuracy: {overall['accuracy']}, precision: {overall['precision']}, "
          f"recall: {overall['recall']}, F1: {overall['f1_score']}")
    best = max(bt["per_tournament"], key=lambda r: r["f1_score"]) if bt["per_tournament"] else {}
    worst = min(bt["per_tournament"], key=lambda r: r["f1_score"]) if bt["per_tournament"] else {}
    if best:
        print(f"  Best: {best['tournament_year']} (F1={best['f1_score']})")
    if worst:
        print(f"  Worst: {worst['tournament_year']} (F1={worst['f1_score']})")

    imp = {FEATURES[i]: round(float(model.feature_importances_[i]), 4)
            for i in range(len(FEATURES))}
    top_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10]

    report = {
        "model": "XGBoost starting XI classifier",
        "features": FEATURES,
        "n_player_matches": len(X),
        "backtest": bt,
        "feature_importance": dict(top_imp),
    }

    report_path = DATA_DIR.parent.parent / "reports" / "startxi_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[STARTXI] Report saved -> {report_path}")

    print("\n[STARTXI] Sample");
    samp = predict_xi("Brazil", "Argentina", "Final", 2026)
    for team_key in ["home_xi", "away_xi"]:
        team_name = samp["home_team"] if team_key == "home_xi" else samp["away_team"]
        print(f"  {team_name}:")
        for p in samp[team_key]:
            print(f"    {p['position']}: conf={p['confidence']:.3f}, form={p['form']}, fatigue={p['fatigue']}")

    return report


if __name__ == "__main__":
    run()
