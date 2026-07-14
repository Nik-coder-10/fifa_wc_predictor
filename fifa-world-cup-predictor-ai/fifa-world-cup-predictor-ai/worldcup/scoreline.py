"""
Exact scoreline prediction model for World Cup matches.
Features: team form, player form, injuries, venue, history, tactics.
Outputs: expected goals, most likely scores, score distributions.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.stats import chi2
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import json, warnings, os
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"
MAX_GOALS = 10
TOP_K = 10
STAGE_CATEGORIES = ["Group Stage", "Round of 16", "Quarter-Final",
                    "Semi-Final", "Final", "Third Place"]
FORMATIONS = ["4-2-3-1", "4-4-2", "3-4-3", "5-3-2", "4-1-4-1",
              "3-5-2", "4-3-3", "4-3-2-1"]
HOME_TACTICAL = [f"home_{f}" for f in FORMATIONS]
AWAY_TACTICAL = [f"away_{f}" for f in FORMATIONS]

FEATURE_COLS = (
    ["strength_diff", "home_strength", "away_strength", "is_knockout", "year_norm",
     "home_avg_rating", "away_avg_rating",
     "home_goal_contrib", "away_goal_contrib",
     "home_venue_adv", "travel_fatigue", "altitude", "venue_influence",
     "home_injuries", "away_injuries", "home_injury_severity", "away_injury_severity",
     "h2h_home_win_pct", "h2h_avg_home_goals", "h2h_avg_away_goals", "h2h_matches",
     "home_recent_gf", "home_recent_ga", "away_recent_gf", "away_recent_ga"]
    + HOME_TACTICAL + AWAY_TACTICAL
)


def load_data():
    dfs = {}
    for name in ["matches", "ratings", "venue_features", "match_details", "injury_events"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            dfs[name] = pd.read_csv(path)
    return dfs


def _player_form_features(df_matches, df_ratings):
    """Per-match avg player rating and goal contributions per team."""
    team_stats = df_ratings.groupby(["match_id", "team_id"]).agg(
        avg_rating=("rating", "mean"),
        goal_contrib=("goals", "sum"),
    ).reset_index()

    hm = df_matches[["match_id", "home_team", "away_team", "home_team_id", "away_team_id"]].copy()
    hf = hm.merge(team_stats, left_on=["match_id", "home_team_id"],
                  right_on=["match_id", "team_id"], how="left")
    af = hm.merge(team_stats, left_on=["match_id", "away_team_id"],
                  right_on=["match_id", "team_id"], how="left")
    return pd.DataFrame({
        "match_id": hm["match_id"],
        "home_avg_rating": hf["avg_rating"].fillna(7.0),
        "away_avg_rating": af["avg_rating"].fillna(7.0),
        "home_goal_contrib": hf["goal_contrib"].fillna(0),
        "away_goal_contrib": af["goal_contrib"].fillna(0),
    })


def _venue_features(df_venue):
    """Venue context features."""
    return df_venue[["match_id", "home_continent_advantage", "travel_fatigue",
                      "altitude", "venue_influence_score"]].rename(columns={
        "home_continent_advantage": "home_venue_adv",
        "venue_influence_score": "venue_influence",
    })


def _tactics_features(df_details):
    """Formation one-hot encoding for home and away."""
    rows = []
    for _, r in df_details.iterrows():
        row = {"match_id": r["match_id"]}
        for f in FORMATIONS:
            row[f"home_{f}"] = 1 if r.get("home_formation") == f else 0
            row[f"away_{f}"] = 1 if r.get("away_formation") == f else 0
        rows.append(row)
    return pd.DataFrame(rows)


def _injury_features(df_matches, df_inj_events):
    """Team-level injury burden per tournament aggregated by nation+year."""
    if "nation" not in df_inj_events.columns:
        return pd.DataFrame({"match_id": df_matches["match_id"],
                              "home_injuries": 0, "away_injuries": 0,
                              "home_injury_severity": 0, "away_injury_severity": 0})

    inj_nation = df_inj_events.groupby(["nation", "tournament_year"]).agg(
        injuries=("severity_weight", "count"),
        severity=("severity_weight", "mean"),
    ).reset_index()

    hm = df_matches[["match_id", "home_team", "away_team", "tournament_year"]].copy()
    hm = hm.merge(inj_nation, left_on=["home_team", "tournament_year"],
                  right_on=["nation", "tournament_year"], how="left")
    hm = hm.merge(inj_nation, left_on=["away_team", "tournament_year"],
                  right_on=["nation", "tournament_year"], how="left",
                  suffixes=("_home", "_away"))
    return pd.DataFrame({
        "match_id": hm["match_id"],
        "home_injuries": hm["injuries_home"].fillna(0).astype(int),
        "away_injuries": hm["injuries_away"].fillna(0).astype(int),
        "home_injury_severity": hm["severity_home"].fillna(0),
        "away_injury_severity": hm["severity_away"].fillna(0),
    })


def _history_features(df_matches):
    """Head-to-head record from all prior World Cup matches."""
    records = {}
    for _, r in df_matches.iterrows():
        home, away = r["home_team"], r["away_team"]
        pair = tuple(sorted([home, away]))
        if pair not in records:
            records[pair] = {"home_wins": 0, "away_wins": 0, "draws": 0,
                              "home_goals": 0, "away_goals": 0, "total": 0}

    rows = []
    for _, r in df_matches.iterrows():
        home, away = r["home_team"], r["away_team"]
        pair = tuple(sorted([home, away]))
        rec = records[pair]
        total = max(rec["total"], 1)
        h2h_home_win_pct = rec["home_wins"] / total if rec["home_wins"] > 0 else 0
        h2h_avg_home_goals = rec["home_goals"] / total if rec["home_goals"] > 0 else 0
        h2h_avg_away_goals = rec["away_goals"] / total if rec["away_goals"] > 0 else 0

        rows.append({"match_id": r["match_id"],
                      "h2h_home_win_pct": h2h_home_win_pct,
                      "h2h_avg_home_goals": h2h_avg_home_goals,
                      "h2h_avg_away_goals": h2h_avg_away_goals,
                      "h2h_matches": rec["total"]})

        rec["total"] += 1
        if r["home_score"] > r["away_score"]:
            rec["home_wins"] += 1
        elif r["home_score"] < r["away_score"]:
            rec["away_wins"] += 1
        else:
            rec["draws"] += 1
        rec["home_goals"] += r["home_score"]
        rec["away_goals"] += r["away_score"]

    return pd.DataFrame(rows)


def _team_form_features(df_matches):
    """Within-tournament running avg of goals scored and conceded."""
    df = df_matches.sort_values(["tournament_year", "match_id"]).copy()
    form_data = {}
    home_rows, away_rows = [], []
    for _, r in df.iterrows():
        year = r["tournament_year"]
        home, away = r["home_team"], r["away_team"]
        key_h = (year, home)
        key_a = (year, away)
        h_rec = form_data.get(key_h, {"gf": [], "ga": []})
        a_rec = form_data.get(key_a, {"gf": [], "ga": []})
        home_recent_gf = np.mean(h_rec["gf"][-5:]) if h_rec["gf"] else 1.23
        home_recent_ga = np.mean(h_rec["ga"][-5:]) if h_rec["ga"] else 1.23
        away_recent_gf = np.mean(a_rec["gf"][-5:]) if a_rec["gf"] else 1.23
        away_recent_ga = np.mean(a_rec["ga"][-5:]) if a_rec["ga"] else 1.23
        home_rows.append({"match_id": r["match_id"],
                           "home_recent_gf": round(home_recent_gf, 4),
                           "home_recent_ga": round(home_recent_ga, 4)})
        away_rows.append({"match_id": r["match_id"],
                           "away_recent_gf": round(away_recent_gf, 4),
                           "away_recent_ga": round(away_recent_ga, 4)})
        h_rec["gf"].append(r["home_score"])
        h_rec["ga"].append(r["away_score"])
        a_rec["gf"].append(r["away_score"])
        a_rec["ga"].append(r["home_score"])
        form_data[key_h] = h_rec
        form_data[key_a] = a_rec

    hf = pd.DataFrame(home_rows)
    af = pd.DataFrame(away_rows)
    merged = hf.merge(af, on="match_id")
    return merged


def build_dataset():
    """Build complete feature matrix and targets for all 856 matches."""
    dfs = load_data()
    df_m = dfs["matches"]
    df_r = dfs["ratings"]
    df_v = dfs["venue_features"]
    df_d = dfs["match_details"]
    df_i = dfs.get("injury_events")

    base = df_m[["match_id", "tournament_year", "stage",
                  "home_score", "away_score", "home_team", "away_team",
                  "home_team_id", "away_team_id"]].copy()
    base["year_norm"] = (base["tournament_year"] - 1930) / (2022 - 1930)
    base["is_knockout"] = base["stage"].apply(
        lambda s: 1 if any(k in str(s) for k in ["Round of 16", "Quarter",
                                                   "Semi", "Final", "Third"]) else 0)

    from .metadata import TEAM_STRENGTHS
    base["home_strength"] = base["home_team"].map(TEAM_STRENGTHS).fillna(60)
    base["away_strength"] = base["away_team"].map(TEAM_STRENGTHS).fillna(60)
    base["strength_diff"] = base["home_strength"] - base["away_strength"]

    features = base[["match_id"]].copy()
    features["strength_diff"] = base["strength_diff"]
    features["home_strength"] = base["home_strength"]
    features["away_strength"] = base["away_strength"]
    features["is_knockout"] = base["is_knockout"]
    features["year_norm"] = base["year_norm"]

    features = features.merge(_player_form_features(df_m, df_r), on="match_id", how="left")
    features = features.merge(_venue_features(df_v), on="match_id", how="left")
    features = features.merge(_tactics_features(df_d), on="match_id", how="left")
    features = features.merge(_injury_features(df_m, df_i), on="match_id", how="left")
    features = features.merge(_history_features(df_m), on="match_id", how="left")
    features = features.merge(_team_form_features(df_m), on="match_id", how="left")

    for col in FEATURE_COLS:
        if col not in features.columns:
            features[col] = 0

    X = features[FEATURE_COLS].fillna(0)
    y_home = df_m["home_score"].values
    y_away = df_m["away_score"].values

    match_info = df_m[["match_id", "tournament_year", "home_team", "away_team", "stage"]].copy()
    return X, y_home, y_away, match_info


def train_expected_goals(X, y_home, y_away):
    """Train XGBoost regressors for home and away expected goals."""
    params = {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": 42, "verbosity": 0,
    }
    model_home = xgb.XGBRegressor(objective="reg:squarederror", **params)
    model_home.fit(X, y_home)

    model_away = xgb.XGBRegressor(objective="reg:squarederror", **params)
    model_away.fit(X, y_away)

    return model_home, model_away


def scoreline_probs(lambda_home, lambda_away, max_goals=MAX_GOALS):
    """Generate full scoreline distribution using independent Poisson."""
    probs = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
            probs[f"{i}-{j}"] = round(float(p), 6)
    total = sum(probs.values())
    if total > 0:
        for k in probs:
            probs[k] = round(probs[k] / total, 6)
    top_scores = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:TOP_K]
    return probs, top_scores


def predict_scoreline(home_team, away_team, stage, tournament_year=2026,
                      models=None, scaler=None):
    """Predict exact scoreline for a single match."""
    X, _, _, _ = build_dataset()
    from .metadata import TEAM_STRENGTHS
    if models is None:
        X_all, yh, ya, _ = build_dataset()
        models = train_expected_goals(X_all, yh, ya)

    home_str = TEAM_STRENGTHS.get(home_team, 60)
    away_str = TEAM_STRENGTHS.get(away_team, 60)
    is_ko = 1 if any(k in str(stage) for k in ["Round of 16", "Quarter",
                                                 "Semi", "Final", "Third"]) else 0
    year_norm = (tournament_year - 1930) / (2022 - 1930)

    row = {"match_id": -1, "strength_diff": home_str - away_str,
           "home_strength": home_str, "away_strength": away_str,
           "is_knockout": is_ko, "year_norm": year_norm,
           "home_avg_rating": 7.3, "away_avg_rating": 7.3,
           "home_goal_contrib": 1.0, "away_goal_contrib": 1.0,
           "home_venue_adv": 0.5, "travel_fatigue": 0.0, "altitude": 100,
           "venue_influence": 0.65,
           "home_injuries": 0, "away_injuries": 0,
           "home_injury_severity": 0, "away_injury_severity": 0,
           "h2h_home_win_pct": 0.4, "h2h_avg_home_goals": 1.2,
           "h2h_avg_away_goals": 1.1, "h2h_matches": 5,
           "home_recent_gf": 1.3, "home_recent_ga": 1.1,
           "away_recent_gf": 1.2, "away_recent_ga": 1.3}
    for f in FORMATIONS:
        row[f"home_{f}"] = 0
        row[f"away_{f}"] = 0
    row["home_4-2-3-1"] = 1
    row["away_4-3-3"] = 1

    input_df = pd.DataFrame([row], columns=FEATURE_COLS).fillna(0)
    for col in FEATURE_COLS:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[FEATURE_COLS]

    lam_home = float(max(0.001, models[0].predict(input_df)[0]))
    lam_away = float(max(0.001, models[1].predict(input_df)[0]))
    probs, top_scores = scoreline_probs(lam_home, lam_away)

    return {
        "match": f"{home_team} vs {away_team}",
        "stage": stage,
        "tournament_year": tournament_year,
        "expected_goals": {"home": round(lam_home, 3), "away": round(lam_away, 3)},
        "total_expected_goals": round(lam_home + lam_away, 3),
        "most_likely_score": top_scores[0][0] if top_scores else "0-0",
        "top_scores": [{score: prob} for score, prob in top_scores],
        "score_distribution_summary": {
            "home_win_pct": round(sum(p for s, p in probs.items()
                                       if int(s.split("-")[0]) > int(s.split("-")[1])), 4),
            "draw_pct": round(sum(p for s, p in probs.items()
                                   if int(s.split("-")[0]) == int(s.split("-")[1])), 4),
            "away_win_pct": round(sum(p for s, p in probs.items()
                                       if int(s.split("-")[0]) < int(s.split("-")[1])), 4),
        },
    }


def _ranked_prob_score(y_true, probs_dict, max_goals=MAX_GOALS):
    """Compute average RPS for home and away goal distributions separately."""
    n_cats = max_goals + 1
    rps_h, rps_a = 0.0, 0.0
    cum_h_pred, cum_a_pred = 0.0, 0.0
    cum_h_true, cum_a_true = 0.0, 0.0
    for i in range(n_cats):
        ph = sum(probs_dict.get(f"{i}-{j}", 0) for j in range(n_cats))
        pa = sum(probs_dict.get(f"{j}-{i}", 0) for j in range(n_cats))
        cum_h_pred += ph
        cum_a_pred += pa
        cum_h_true += 1.0 if i >= y_true[0] else 0.0
        cum_a_true += 1.0 if i >= y_true[1] else 0.0
        rps_h += (cum_h_pred - cum_h_true / n_cats) ** 2
        rps_a += (cum_a_pred - cum_a_true / n_cats) ** 2
    denom = n_cats - 1
    return (rps_h / denom + rps_a / denom) / 2 if denom > 0 else 0.0


def evaluate_model():
    """Leave-one-tournament-out evaluation of scoreline predictions."""
    X_all, y_home, y_away, match_info = build_dataset()
    df_m = load_data()["matches"]
    years = sorted(df_m["tournament_year"].unique())

    all_mae_h, all_mae_a, all_mae_total = [], [], []
    all_brier_scores = []
    all_rps_scores = []
    all_goals_actual, all_goals_pred = [], []
    results_by_tournament = []

    for holdout_year in years:
        train_idx = df_m["tournament_year"].values != holdout_year
        test_idx = df_m["tournament_year"].values == holdout_year

        X_train = X_all.iloc[train_idx]
        yh_train, ya_train = y_home[train_idx], y_away[train_idx]
        X_test = X_all.iloc[test_idx]
        yh_test, ya_test = y_home[test_idx], y_away[test_idx]
        test_info = match_info.iloc[test_idx]

        mh, ma = train_expected_goals(X_train, yh_train, ya_train)
        pred_h = mh.predict(X_test)
        pred_a = ma.predict(X_test)

        mae_h = np.mean(np.abs(pred_h - yh_test))
        mae_a = np.mean(np.abs(pred_a - ya_test))
        mae_total = np.mean(np.abs(pred_h + pred_a - (yh_test + ya_test)))
        all_mae_h.append(mae_h)
        all_mae_a.append(mae_a)
        all_mae_total.append(mae_total)
        all_goals_actual.extend(yh_test.tolist())
        all_goals_actual.extend(ya_test.tolist())
        all_goals_pred.extend(pred_h.tolist())
        all_goals_pred.extend(pred_a.tolist())

        brier_total, rps_total, count = 0.0, 0.0, 0
        for idx in range(len(yh_test)):
            lh, la = max(0.001, pred_h[idx]), max(0.001, pred_a[idx])
            probs, _ = scoreline_probs(lh, la)
            y_true = np.array([yh_test.iloc[idx] if hasattr(yh_test, "iloc") else yh_test[idx],
                               ya_test.iloc[idx] if hasattr(ya_test, "iloc") else ya_test[idx]])
            true_score = f"{int(y_true[0])}-{int(y_true[1])}"
            pred_prob = probs.get(true_score, 0)
            brier_total += (1 - pred_prob) ** 2 + sum(
                probs.get(f"{i}-{j}", 0) ** 2
                for i in range(MAX_GOALS + 1)
                for j in range(MAX_GOALS + 1)
                if f"{i}-{j}" != true_score
            )
            rps_total += _ranked_prob_score(y_true, probs)
            count += 1

        avg_brier = round(brier_total / count, 4) if count > 0 else 0
        avg_rps = round(rps_total / count, 4) if count > 0 else 0

        yh_test_v = yh_test.values if hasattr(yh_test, "values") else yh_test
        ya_test_v = ya_test.values if hasattr(ya_test, "values") else ya_test
        pred_h_v = np.array(pred_h)
        pred_a_v = np.array(pred_a)
        exact_match = np.mean((np.round(pred_h_v) == yh_test_v) &
                              (np.round(pred_a_v) == ya_test_v))

        results_by_tournament.append({
            "tournament_year": int(holdout_year),
            "n_matches": int(len(yh_test)),
            "mae_home": round(float(mae_h), 4),
            "mae_away": round(float(mae_a), 4),
            "mae_total_goals": round(float(mae_total), 4),
            "brier_multi": avg_brier,
            "rps": avg_rps,
            "exact_match_accuracy": round(float(exact_match), 4),
        })

    overall_mae_h = round(float(np.mean(all_mae_h)), 4)
    overall_mae_a = round(float(np.mean(all_mae_a)), 4)
    overall_mae_total = round(float(np.mean(all_mae_total)), 4)

    actual_arr = np.array(all_goals_actual)
    pred_arr = np.array(all_goals_pred)
    corr = np.corrcoef(actual_arr, pred_arr)[0, 1] if len(actual_arr) > 1 else 0

    return {
        "per_tournament": results_by_tournament,
        "overall": {
            "mae_home_goals": overall_mae_h,
            "mae_away_goals": overall_mae_a,
            "mae_total_goals": overall_mae_total,
            "goal_correlation": round(float(corr), 4),
            "n_matches": len(match_info),
            "n_tournaments": len(years),
        }
    }


def run():
    """Train final model, evaluate with backtest, save report, show predictions."""
    print("[SCORELINE] Building dataset...")
    X, yh, ya, info = build_dataset()
    print(f"  Features: {X.shape[1]}, Matches: {len(X)}")

    print("[SCORELINE] Training final expected goals model...")
    mh, ma = train_expected_goals(X, yh, ya)
    pred_h = mh.predict(X)
    pred_a = ma.predict(X)
    mae = float(np.mean(np.abs(pred_h - yh))) + float(np.mean(np.abs(pred_a - ya)))
    print(f"  Training MAE (home+away): {mae:.4f}")

    print("[SCORELINE] Running leave-one-tournament-out evaluation...")
    eval_results = evaluate_model()
    overall = eval_results["overall"]
    print(f"  Overall MAE home: {overall['mae_home_goals']}, away: {overall['mae_away_goals']}")
    print(f"  Total goals MAE: {overall['mae_total_goals']}")
    print(f"  Goal correlation: {overall['goal_correlation']}")

    feat_imp_h = {FEATURE_COLS[i]: round(float(mh.feature_importances_[i]), 4)
                   for i in range(len(FEATURE_COLS))}
    feat_imp_a = {FEATURE_COLS[i]: round(float(ma.feature_importances_[i]), 4)
                   for i in range(len(FEATURE_COLS))}
    top_h = sorted(feat_imp_h.items(), key=lambda x: x[1], reverse=True)[:10]
    top_a = sorted(feat_imp_a.items(), key=lambda x: x[1], reverse=True)[:10]

    report = {
        "model": "XGBoost regression + Poisson scoreline distribution",
        "features": list(FEATURE_COLS),
        "n_matches": len(X),
        "n_features": X.shape[1],
        "evaluation": eval_results,
        "feature_importance": {
            "home_goals": dict(top_h),
            "away_goals": dict(top_a),
        },
    }

    report_path = DATA_DIR.parent.parent / "reports" / "scoreline_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[SCORELINE] Report saved -> {report_path}")

    print("\n[SCORELINE] Sample predictions:")
    samples = [
        ("Brazil", "Argentina", "Final", 2026),
        ("France", "England", "Semi-Final", 2026),
        ("Germany", "Italy", "Quarter-Final", 2026),
    ]
    for ht, at, st, yr in samples:
        result = predict_scoreline(ht, at, st, yr, (mh, ma))
        eg = result["expected_goals"]
        print(f"  {ht} vs {at} ({st}): xG {eg['home']:.2f}-{eg['away']:.2f}, "
              f"most likely: {result['most_likely_score']}")
        top3 = result["top_scores"][:3]
        top3_str = ", ".join([f"{list(s.keys())[0]} ({list(s.values())[0]:.1%})" for s in top3])
        print(f"    Top 3: {top3_str}")

    return report


if __name__ == "__main__":
    run()
