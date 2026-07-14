"""
Substitution prediction model.
Predicts:
- substitution timing (minute)
- replacement player/position
- tactical reason
"""
import numpy as np
import pandas as pd
import json, warnings, os
from pathlib import Path
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

TIMING_FEATURES = [
    "sub_number", "sub_team_is_home", "is_knockout", "team_strength",
    "opp_strength", "player_off_fatigue", "player_off_has_card",
    "player_off_age", "match_importance", "year_norm",
]


def load_data():
    dfs = {}
    for name in ["matches", "substitutions", "lineups", "ratings",
                  "player_features", "cards", "venue_features"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            dfs[name] = pd.read_csv(path)
    return dfs


def assign_tactical_reason(row):
    reasons = []
    if row.get("player_off_has_card", 0):
        reasons.append("disciplinary_protection")
    if row.get("score_diff", 0) < 0 and row.get("on_position") in ("FWD", "MID"):
        reasons.append("attacking_shift")
    if row.get("score_diff", 0) > 0 and row.get("on_position") in ("DEF", "GK"):
        reasons.append("defensive_consolidation")
    if row.get("minute", 70) > 70 and row.get("player_off_fatigue", 0.5) > 0.6:
        reasons.append("fresh_legs")
    if row.get("off_position") and row.get("off_position") == row.get("on_position"):
        reasons.append("like_for_like")
    if row.get("minute", 70) < 65:
        reasons.append("injury_precaution")
    return reasons[0] if reasons else "tactical_rest"


def build_dataset():
    """Build substitution event dataset with features for timing + patterns."""
    dfs = load_data()
    df_m = dfs["matches"]
    df_s = dfs["substitutions"]
    df_l = dfs["lineups"]
    df_r = dfs["ratings"]
    df_pf = dfs["player_features"]
    df_c = dfs["cards"]

    from .metadata import TEAM_STRENGTHS

    pos_lu = df_l[["player_id", "position"]].drop_duplicates("player_id")
    pos_lu = pos_lu.set_index("player_id")["position"].to_dict()
    pf_pos = df_pf[["player_id", "position"]].drop_duplicates("player_id")
    pf_pos = pf_pos.set_index("player_id")["position"].to_dict()

    df = df_s.merge(
        df_m[["match_id", "tournament_year", "stage", "home_team", "away_team",
              "home_score", "away_score", "home_team_id", "away_team_id"]],
        on="match_id", how="left"
    )

    df["sub_number"] = df.groupby(["match_id", "team"]).cumcount() + 1
    df["sub_team_is_home"] = (df["team"] == "home").astype(int)
    df["is_knockout"] = df["stage"].apply(
        lambda s: 1 if any(k in str(s) for k in ["Round of 16", "Quarter",
                                                   "Semi", "Final", "Third"]) else 0)
    df["year_norm"] = (df["tournament_year"] - 1930) / (2022 - 1930)
    df["score_diff"] = df.apply(
        lambda r: r["home_score"] - r["away_score"] if r["team"] == "home"
        else r["away_score"] - r["home_score"], axis=1)
    df["team_strength"] = df.apply(
        lambda r: TEAM_STRENGTHS.get(r["home_team"] if r["team"] == "home" else r["away_team"], 60),
        axis=1)
    df["opp_strength"] = df.apply(
        lambda r: TEAM_STRENGTHS.get(r["away_team"] if r["team"] == "home" else r["home_team"], 60),
        axis=1)

    df["off_position"] = df["player_off_id"].map(pos_lu).fillna("MID")
    df["on_position"] = df["player_on_id"].map(pf_pos).fillna("MID")

    r_agg = df_r.groupby(["match_id", "player_id"]).agg(
        p_minutes=("minutes_played", "sum")).reset_index()
    df = df.merge(r_agg, left_on=["match_id", "player_off_id"],
                   right_on=["match_id", "player_id"], how="left", suffixes=("", "_r"))
    fatigue_ratio = df["p_minutes"].fillna(0) / 90.0
    df["player_off_fatigue"] = fatigue_ratio.clip(0, 1).fillna(0.5)

    pf_off = df_pf[["player_id", "tournament_year", "age", "club_form",
                     "international_form", "fatigue", "market_value_eur"]].copy()
    pf_off.columns = ["player_id", "tournament_year", "off_age",
                       "off_club_form", "off_int_form", "off_fatigue", "off_market_val"]
    df = df.merge(pf_off, left_on=["player_off_id", "tournament_year"],
                   right_on=["player_id", "tournament_year"], how="left", suffixes=("", "_pf"))
    df["player_off_age"] = df["off_age"].fillna(27)
    for c in ["off_club_form", "off_int_form"]:
        df[c] = df[c].fillna(0.5)
    df["off_fatigue"] = df["off_fatigue"].fillna(0.5)
    df["off_market_val"] = df["off_market_val"].fillna(0)

    card_pre = df_c[df_c["card_type"] == "yellow"].copy()
    card_pre["player_off_has_card"] = 1
    card_pre = card_pre[["match_id", "player_id", "player_off_has_card"]].drop_duplicates(
        subset=["match_id", "player_id"])
    df = df.merge(card_pre, left_on=["match_id", "player_off_id"],
                   right_on=["match_id", "player_id"], how="left", suffixes=("", "_c"))
    df["player_off_has_card"] = df["player_off_has_card"].fillna(0).astype(int)

    df["match_importance"] = df["is_knockout"] * 0.5 + 0.5
    df["tactical_reason"] = df.apply(assign_tactical_reason, axis=1)

    for col in ["p_minutes", "off_age", "off_club_form", "off_int_form",
                 "off_fatigue", "off_market_val", "player_id_r", "player_id_c"]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    X_timing = df[TIMING_FEATURES].fillna(0)
    y_timing = df["minute"].values

    # Substitution patterns by position
    patterns = df.groupby(["sub_number", "off_position", "on_position"]).size().reset_index(name="count")
    patterns = patterns.sort_values(["sub_number", "count"], ascending=[True, False])

    return df, X_timing, y_timing, patterns, dfs


def train_timing_model(X_timing, y_timing):
    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0,
    )
    model.fit(X_timing, y_timing)
    return model


def predict_subs(match_id, model_timing, dfs=None):
    """Predict substitutions for a match. Returns timing, replacement, reason."""
    if dfs is None:
        dfs = load_data()
    df_m = dfs["matches"]
    df_s = dfs["substitutions"]
    df_l = dfs["lineups"]
    df_pf = dfs["player_features"]

    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    actual_subs = df_s[df_s["match_id"] == match_id]
    if len(actual_subs) == 0:
        return {"match_id": match_id, "error": "no subs"}

    from .metadata import TEAM_STRENGTHS
    home_name, away_name = match_row["home_team"], match_row["away_team"]
    home_str = TEAM_STRENGTHS.get(home_name, 60)
    away_str = TEAM_STRENGTHS.get(away_name, 60)
    is_ko = 1 if any(k in str(match_row["stage"]) for k in
                     ["Round of 16", "Quarter", "Semi", "Final", "Third"]) else 0
    year_norm = (match_row["tournament_year"] - 1930) / (2022 - 1930)
    match_score_diff = match_row["home_score"] - match_row["away_score"]

    pf_pos = df_pf[["player_id", "position"]].drop_duplicates("player_id")
    pf_pos = pf_pos.set_index("player_id")["position"].to_dict()
    lu_pos = df_l[["player_id", "position"]].drop_duplicates("player_id")
    lu_pos = lu_pos.set_index("player_id")["position"].to_dict()

    # Build bench player pool from player_features + lineups for this match
    team_rosters = {}
    for team in ["home", "away"]:
        team_name = home_name if team == "home" else away_name
        team_id = match_row["home_team_id"] if team == "home" else match_row["away_team_id"]
        starters = set(df_l[(df_l["match_id"] == match_id) & (df_l["team_id"] == team_id)]["player_id"])
        all_team_players = set()
        for pid in df_pf[df_pf["tournament_year"] == match_row["tournament_year"]]["player_id"]:
            all_team_players.add(pid)
        # Get on-field players after each sub
        on_field = list(starters)
        bench = [p for p in all_team_players if p not in starters and pf_pos.get(p, "MID") != "GK"]
        team_rosters[team] = {
            "starters": list(starters),
            "bench": bench[:6],
            "team_name": team_name,
            "team_id": team_id,
        }

    predictions = []
    for _, sub_row in actual_subs.iterrows():
        team = sub_row["team"]
        sub_num = actual_subs[actual_subs["team"] == team].index.get_loc(sub_row.name) + 1
        roster = team_rosters[team]
        team_str = home_str if team == "home" else away_str
        opp_str = away_str if team == "home" else home_str
        off_pid = sub_row["player_off_id"]
        on_pid = sub_row["player_on_id"]

        feat = {
            "sub_number": sub_num,
            "sub_team_is_home": 1 if team == "home" else 0,
            "is_knockout": is_ko,
            "team_strength": team_str,
            "opp_strength": opp_str,
            "player_off_fatigue": 0.5,
            "player_off_has_card": 0,
            "player_off_age": 27,
            "match_importance": 0.5 + is_ko * 0.5,
            "year_norm": year_norm,
        }
        pred_timing = float(model_timing.predict(pd.DataFrame([feat]))[0])

        off_pos = lu_pos.get(off_pid, pf_pos.get(off_pid, "MID"))
        on_pos = pf_pos.get(on_pid, "MID")

        reason = assign_tactical_reason({
            "minute": pred_timing,
            "player_off_has_card": 0,
            "score_diff": match_score_diff if team == "home" else -match_score_diff,
            "on_position": on_pos,
            "off_position": off_pos,
            "player_off_fatigue": 0.5,
        })

        # Replacement prediction: generate bench candidates and rank
        bench_candidates = []
        for bid in roster["bench"]:
            bpos = pf_pos.get(bid, "MID")
            bp = df_pf[(df_pf["player_id"] == bid) &
                       (df_pf["tournament_year"] == match_row["tournament_year"])]
            if len(bp) == 0:
                continue
            br = bp.iloc[0]
            bench_candidates.append({
                "player_id": int(bid),
                "position": bpos,
                "club_form": float(br["club_form"]),
                "fatigue": float(br["fatigue"]),
            })

        bench_candidates.sort(key=lambda x: x["club_form"], reverse=True)

        predictions.append({
            "team": team,
            "sub_number": sub_num,
            "predicted_minute": round(pred_timing, 1),
            "actual_minute": int(sub_row["minute"]),
            "timing_error_min": round(abs(pred_timing - sub_row["minute"]), 1),
            "player_off": {"id": int(off_pid), "name": str(sub_row["player_off_name"]), "position": off_pos},
            "player_on": {"id": int(on_pid), "name": str(sub_row["player_on_name"]), "position": on_pos},
            "predicted_tactical_reason": reason,
            "bench_available": [{
                "player_id": c["player_id"],
                "position": c["position"],
                "form": round(c["club_form"], 2),
            } for c in bench_candidates[:8]],
        })

    return {
        "match_id": match_id,
        "match": f"{home_name} vs {away_name}",
        "tournament_year": int(match_row["tournament_year"]),
        "stage": str(match_row["stage"]),
        "predictions": predictions,
    }


def backtest():
    """Leave-one-tournament-out backtest for substitution timing."""
    df, X_timing, y_timing, patterns, dfs = build_dataset()
    df_m = dfs["matches"]
    years = sorted(df_m["tournament_year"].unique())
    timing_errors = []
    per_tournament = []

    for holdout_year in years:
        train_mask = df["tournament_year"] != holdout_year
        test_mask = df["tournament_year"] == holdout_year
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        X_train = X_timing[train_mask]
        y_train = y_timing[train_mask]
        X_test = X_timing[test_mask]
        y_test = y_timing[test_mask]
        try:
            model = train_timing_model(X_train, y_train)
        except Exception:
            continue
        preds = model.predict(X_test)
        mae = float(np.abs(preds - y_test).mean())
        rmse = float(np.sqrt(((preds - y_test) ** 2).mean()))
        timing_errors.extend(list(np.abs(preds - y_test)))
        per_tournament.append({
            "tournament_year": int(holdout_year),
            "n_subs": int(test_mask.sum()),
            "mae_minutes": round(mae, 2),
            "rmse_minutes": round(rmse, 2),
        })

    overall_mae = float(np.mean(timing_errors)) if timing_errors else 0
    overall_rmse = float(np.sqrt(np.mean(np.array(timing_errors) ** 2))) if timing_errors else 0

    return {
        "per_tournament": per_tournament,
        "overall": {
            "mae_minutes": round(overall_mae, 2),
            "rmse_minutes": round(overall_rmse, 2),
            "n_subs": len(timing_errors),
            "n_tournaments": len(per_tournament),
        },
        "status": "ok" if len(per_tournament) > 0 else "no_results",
    }


def run():
    """Full pipeline: backtest, report, sample prediction."""
    print("[SUB] Building substitution dataset...")
    df, X_timing, y_timing, patterns, dfs = build_dataset()
    baseline = float(np.abs(y_timing - y_timing.mean()).mean())
    print(f"  Total sub events: {len(df)}, timing baseline MAE (mean): {baseline:.2f} min")

    print("[SUB] Training timing model...")
    timing_model = train_timing_model(X_timing, y_timing)
    train_pred = timing_model.predict(X_timing)
    train_mae = float(np.abs(train_pred - y_timing).mean())
    print(f"  Training MAE: {train_mae:.2f} min")

    print("[SUB] Running leave-one-tournament-out backtest...")
    bt = backtest()
    o = bt["overall"]
    print(f"  Test MAE: {o['mae_minutes']} min, RMSE: {o['rmse_minutes']} min")
    best = min(bt["per_tournament"], key=lambda r: r["mae_minutes"]) if bt["per_tournament"] else {}
    worst = max(bt["per_tournament"], key=lambda r: r["mae_minutes"]) if bt["per_tournament"] else {}
    if best:
        print(f"  Best: {best['tournament_year']} (MAE={best['mae_minutes']})")
    if worst:
        print(f"  Worst: {worst['tournament_year']} (MAE={worst['mae_minutes']})")

    print("[SUB] Substitution patterns (sub#, off_pos -> on_pos):")
    for sn in sorted(patterns["sub_number"].unique()):
        top = patterns[patterns["sub_number"] == sn].head(3)
        for _, r in top.iterrows():
            print(f"  Sub #{int(r['sub_number'])}: {r['off_position']} -> {r['on_position']} ({int(r['count'])}x)")

    print(f"\n[SUB] Sample prediction for match 1:")
    samp = predict_subs(1, timing_model, dfs)
    for p in samp.get("predictions", []):
        to = p["player_off"]["name"]
        ti = p["player_on"]["name"]
        print(f"  {p['team']} #{p['sub_number']}: predicted {p['predicted_minute']}'"
              f" (actual {p['actual_minute']}', err={p['timing_error_min']}')"
              f" - {to} ({p['player_off']['position']}) OUT,"
              f" {ti} ({p['player_on']['position']}) IN"
              f" [{p['predicted_tactical_reason']}]")

    imp = {TIMING_FEATURES[i]: round(float(timing_model.feature_importances_[i]), 4)
            for i in range(len(TIMING_FEATURES))}
    top_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Timing feature importance: {dict(top_imp)}")

    reason_dist = df["tactical_reason"].value_counts().to_dict()
    print(f"  Tactical reason distribution: {reason_dist}")

    report = {
        "model": "XGBoost substitution predictor",
        "timing_features": TIMING_FEATURES,
        "n_subs": len(df),
        "timing_backtest": bt,
        "feature_importance_timing": dict(top_imp),
        "tactical_reason_distribution": reason_dist,
        "substitution_patterns": patterns.to_dict("records") if len(patterns) > 0 else [],
    }

    report_path = DATA_DIR.parent.parent / "reports" / "substitution_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[SUB] Report saved -> {report_path}")

    return report


if __name__ == "__main__":
    run()
