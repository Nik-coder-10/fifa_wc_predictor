"""
Extra time & penalty prediction model.
Predicts:
- probability of extra time in knockout matches
- fatigue impact during extra time
- bench depth analysis
- penalty shootout likelihood and winner
"""
import numpy as np
import pandas as pd
import json, warnings, os, math
from pathlib import Path
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

ET_FEATURES = [
    "home_strength", "away_strength", "strength_diff",
    "stage_norm", "year_norm", "is_final", "is_semi",
]


def load_data():
    dfs = {}
    for name in ["matches", "match_details", "lineups", "ratings",
                  "player_features", "substitutions", "penalties",
                  "venue_features"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            dfs[name] = pd.read_csv(path)
    return dfs


def build_et_dataset():
    """Build dataset for extra time prediction from knockout matches."""
    dfs = load_data()
    df_m = dfs["matches"]
    df_md = dfs["match_details"]

    from .metadata import TEAM_STRENGTHS

    knockout = df_m[df_m["stage"].str.contains(
        "Round of 16|Quarter|Semi|Final|Third", na=False)].copy()
    knockout = knockout.merge(
        df_md[["match_id", "extra_time", "penalty_shootout",
               "home_penalty_score", "away_penalty_score"]],
        on="match_id", how="left"
    )
    knockout["extra_time"] = knockout["extra_time"].fillna(0).astype(int)
    knockout["penalty_shootout"] = knockout["penalty_shootout"].fillna(0).astype(int)
    knockout["home_strength"] = knockout["home_team"].map(TEAM_STRENGTHS).fillna(60)
    knockout["away_strength"] = knockout["away_team"].map(TEAM_STRENGTHS).fillna(60)
    knockout["strength_diff"] = knockout["home_strength"] - knockout["away_strength"]
    knockout["stage_norm"] = knockout["stage"].apply(
        lambda s: {"Round of 16": 0.2, "Quarter-Final": 0.4,
                    "Semi-Final": 0.6, "Final": 0.8, "Third Place": 0.3}.get(s, 0.5))
    knockout["year_norm"] = (knockout["tournament_year"] - 1930) / (2022 - 1930)
    knockout["is_final"] = (knockout["stage"] == "Final").astype(int)
    knockout["is_semi"] = (knockout["stage"] == "Semi-Final").astype(int)

    X_et = knockout[ET_FEATURES].fillna(0)
    y_et = knockout["extra_time"].values

    # Penalty dataset (subset with extra_time)
    et_subset = knockout[knockout["extra_time"] == 1].copy()
    X_pen = et_subset[ET_FEATURES].fillna(0)
    y_pen = et_subset["penalty_shootout"].values
    y_pen_home_win = (
        (et_subset["home_penalty_score"].fillna(0) >
         et_subset["away_penalty_score"].fillna(0))
    ).astype(int).values if len(et_subset) > 0 else np.array([])

    return knockout, X_et, y_et, X_pen, y_pen, y_pen_home_win, dfs


def _score_probs(home_strength, away_strength):
    """Approximate probability of draw given team strengths."""
    diff = home_strength - away_strength
    base_draw = 0.26
    strength_factor = 1.0 - min(abs(diff) / 60, 0.8)
    return base_draw * strength_factor


def _et_goal_prob():
    """Probability of a goal being scored in extra time (synthetic model)."""
    return 1.0 / 7.0


def _penalty_win_prob(home_advantage=True):
    """Approximate penalty win probability accounting for home advantage."""
    base = 0.5
    home_bump = 0.02
    return base + home_bump if home_advantage else base - home_bump


def train_et_model(X_et, y_et):
    """Train XGBoost classifier for extra time prediction."""
    if X_et.shape[0] < 10:
        return None
    pos_weight = (y_et.sum() / len(y_et)) ** -1 if y_et.sum() > 0 and y_et.sum() < len(y_et) else 1
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        scale_pos_weight=pos_weight, random_state=42, verbosity=0,
    )
    model.fit(X_et, y_et)
    return model


def train_penalty_model(X_pen, y_pen):
    """Train XGBoost classifier for penalty shootout prediction."""
    if X_pen.shape[0] < 5:
        return None
    pos_weight = (y_pen.sum() / len(y_pen)) ** -1 if y_pen.sum() > 0 and y_pen.sum() < len(y_pen) else 1
    model = xgb.XGBClassifier(
        n_estimators=50, max_depth=2, learning_rate=0.1,
        scale_pos_weight=pos_weight, random_state=42, verbosity=0,
    )
    model.fit(X_pen, y_pen)
    return model


def simulate_fatigue(dfs, match_id, extra_time=True):
    """Simulate fatigue impact during extra time for a given match."""
    df_r = dfs["ratings"]
    df_pf = dfs["player_features"]
    df_s = dfs["substitutions"]
    df_m = dfs["matches"]
    df_md = dfs["match_details"]

    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    year = match_row["tournament_year"]

    # Get all players who played in this match
    players = df_r[df_r["match_id"] == match_id].copy()
    if len(players) == 0:
        return {"error": "no player data"}

    # Sub-on players (they came on later, less fatigued)
    sub_on_ids = set(df_s[df_s["match_id"] == match_id]["player_on_id"].unique())

    # Player features for base fatigue
    pf_data = df_pf[df_pf["tournament_year"] == year].copy()
    pf_map = pf_data.set_index("player_id").to_dict(orient="index")

    fatigue_report = []
    for _, p in players.iterrows():
        pid = p["player_id"]
        base_minutes = p["minutes_played"]
        is_sub = pid in sub_on_ids

        # Base fatigue from minutes played
        fatigue_90 = min(base_minutes / 90.0, 1.0)

        # Extra time adds 30 more minutes of fatigue
        if extra_time:
            et_fatigue = min(30.0 / 90.0, 1.0 - fatigue_90)
            total_fatigue = min(fatigue_90 + et_fatigue * 0.7, 1.0)
        else:
            total_fatigue = fatigue_90
            et_fatigue = 0

        # Player form from features
        pf_info = pf_map.get(pid, {})
        club_form = pf_info.get("club_form", 5)
        fatigue_base = pf_info.get("fatigue", 0.5)

        # Penalty-taking ability (inversely related to fatigue, positively with form)
        pen_ability = club_form * 0.15 + (1 - total_fatigue) * 0.35 + 5.0

        fatigue_report.append({
            "player_id": int(pid),
            "minutes_played": int(base_minutes),
            "is_substitute": bool(is_sub),
            "base_fatigue_90min": round(fatigue_90, 4),
            "et_fatigue_increment": round(et_fatigue, 4),
            "total_fatigue": round(total_fatigue, 4),
            "club_form": round(club_form, 2),
            "penalty_ability": round(pen_ability, 2),
        })

    fatigue_report.sort(key=lambda x: x["total_fatigue"], reverse=True)
    return fatigue_report


def simulate_bench_depth(dfs, match_id, extra_time=True):
    """Analyze bench depth for extra time."""
    df_l = dfs["lineups"]
    df_r = dfs["ratings"]
    df_pf = dfs["player_features"]
    df_s = dfs["substitutions"]
    df_m = dfs["matches"]

    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    year = match_row["tournament_year"]

    pf_data = df_pf[df_pf["tournament_year"] == year].copy()
    pf_map = pf_data.set_index("player_id").to_dict(orient="index")

    from .metadata import TEAM_STRENGTHS

    result = {}
    for team in ["home", "away"]:
        team_name = match_row[f"{team}_team"]
        team_id = match_row[f"{team}_team_id"]
        team_strength = TEAM_STRENGTHS.get(team_name, 60)

        starters = set(df_l[(df_l["match_id"] == match_id) &
                            (df_l["team_id"] == team_id)]["player_id"])
        team_players = set(df_r[(df_r["match_id"] == match_id) &
                                (df_r["team_id"] == team_id)]["player_id"].unique())
        bench_ids = team_players - starters

        sub_on_ids = set(df_s[(df_s["match_id"] == match_id) &
                              (df_s["team"] == team)]["player_on_id"].unique())

        available_bench = []
        used_subs = []
        for pid in list(starters) + list(bench_ids):
            pf_info = pf_map.get(pid, {})
            is_starter = pid in starters
            was_subbed_on = pid in sub_on_ids

            if not is_starter:
                fresh_minutes = 120 if extra_time else 90
                available_bench.append({
                    "player_id": int(pid),
                    "position": pf_info.get("position", "MID"),
                    "club_form": round(pf_info.get("club_form", 5), 2),
                    "fatigue": 0.1,
                    "fresh_minutes": fresh_minutes,
                })
            if was_subbed_on:
                used_subs.append(int(pid))

        available_bench.sort(key=lambda x: x["club_form"], reverse=True)

        avg_bench_form = np.mean([b["club_form"] for b in available_bench]) if available_bench else 0
        bench_score = avg_bench_form * 0.4 + len(available_bench) * 2.0 + team_strength * 0.05

        result[team] = {
            "team_name": team_name,
            "team_strength": team_strength,
            "n_starters_in_ratings": len(starters),
            "n_bench_available": len(available_bench),
            "n_subs_used": len(used_subs),
            "avg_bench_form": round(float(avg_bench_form), 2),
            "bench_depth_score": round(float(bench_score), 2),
            "available_bench": available_bench,
        }

    return result


def simulate_penalty_shootout(dfs, match_id, n_trials=1000):
    """Simulate penalty shootout outcome using Monte Carlo."""
    df_m = dfs["matches"]
    df_pf = dfs["player_features"]
    df_r = dfs["ratings"]

    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    year = match_row["tournament_year"]

    pf_data = df_pf[df_pf["tournament_year"] == year].copy()
    pf_map = pf_data.set_index("player_id").to_dict(orient="index")

    home_tid = match_row["home_team_id"]
    away_tid = match_row["away_team_id"]
    home_name = match_row["home_team"]
    away_name = match_row["away_team"]

    def _get_shooters(team_id):
        players = df_r[(df_r["match_id"] == match_id) &
                       (df_r["team_id"] == team_id)].drop_duplicates("player_id")
        shooters = []
        for _, p in players.iterrows():
            pf_info = pf_map.get(p["player_id"], {})
            form = pf_info.get("club_form", 5)
            fatigue = p["minutes_played"] / 120.0 if p["minutes_played"] > 90 else p["minutes_played"] / 90.0
            pen_skill = 0.65 + form * 0.04 - fatigue * 0.1
            pen_skill = min(max(pen_skill, 0.3), 0.95)
            shooters.append({"player_id": int(p["player_id"]), "skill": pen_skill})
        shooters.sort(key=lambda x: x["skill"], reverse=True)
        return shooters[:5]

    home_shooters = _get_shooters(home_tid)
    away_shooters = _get_shooters(away_tid)

    home_wins = 0
    for _ in range(n_trials):
        h_score, a_score = 0, 0
        for rnd in range(5):
            if rnd < len(home_shooters):
                if np.random.random() < home_shooters[rnd]["skill"]:
                    h_score += 1
            if rnd < len(away_shooters):
                if np.random.random() < away_shooters[rnd]["skill"]:
                    a_score += 1
        if h_score > a_score:
            home_wins += 1
        elif h_score == a_score:
            i = 0
            while h_score == a_score:
                if i < len(home_shooters):
                    if np.random.random() < home_shooters[i]["skill"]:
                        h_score += 1
                if i < len(away_shooters):
                    if np.random.random() < away_shooters[i]["skill"]:
                        a_score += 1
                i += 1
                if i > 10:
                    break
            if h_score > a_score:
                home_wins += 1

    home_win_pct = home_wins / n_trials

    return {
        "match_id": match_id,
        "home_team": home_name,
        "away_team": away_name,
        "home_shooters": home_shooters,
        "away_shooters": away_shooters,
        "home_win_probability": round(float(home_win_pct), 4),
        "away_win_probability": round(1.0 - float(home_win_pct), 4),
        "n_trials": n_trials,
    }


def predict_et(home_team, away_team, stage, tournament_year=2026):
    """Full extra time prediction for a hypothetical match."""
    from .metadata import TEAM_STRENGTHS

    home_str = TEAM_STRENGTHS.get(home_team, 60)
    away_str = TEAM_STRENGTHS.get(away_team, 60)
    strength_diff = home_str - away_str
    stage_norm = {"Round of 16": 0.2, "Quarter-Final": 0.4,
                   "Semi-Final": 0.6, "Final": 0.8}.get(stage, 0.5)
    year_norm = (tournament_year - 1930) / (2022 - 1930)
    is_final = 1 if stage == "Final" else 0
    is_semi = 1 if stage == "Semi-Final" else 0

    draw_prob = _score_probs(home_str, away_str)
    et_prob = draw_prob

    home_et_win = _et_goal_prob() * (1 - _et_goal_prob() * 0.5)
    away_et_win = _et_goal_prob() * (1 - _et_goal_prob() * 0.5)
    et_draw = 1.0 - home_et_win - away_et_win

    home_pen_win = _penalty_win_prob(home_advantage=True)
    away_pen_win = 1.0 - home_pen_win

    prob_home_win = (
        (1 - draw_prob) * 0.5 +
        draw_prob * (home_et_win + et_draw * home_pen_win)
    )
    prob_away_win = (
        (1 - draw_prob) * 0.5 +
        draw_prob * (away_et_win + et_draw * away_pen_win)
    )

    return {
        "home_team": home_team,
        "away_team": away_team,
        "stage": stage,
        "tournament_year": tournament_year,
        "team_strengths": {"home": home_str, "away": away_str},
        "extra_time_probability": round(float(et_prob), 4),
        "breakdown": {
            "draw_in_90min_probability": round(float(draw_prob), 4),
            "per_team_et_goal_probability": round(float(_et_goal_prob()), 4),
        },
        "extra_time_outcome_given_draw": {
            "home_wins_in_et": round(float(home_et_win), 4),
            "away_wins_in_et": round(float(away_et_win), 4),
            "goes_to_penalties": round(float(et_draw), 4),
        },
        "penalty_shootout": {
            "probability_given_et": round(float(et_draw), 4),
            "home_win_probability": round(float(home_pen_win), 4),
            "away_win_probability": round(float(away_pen_win), 4),
        },
        "overall_win_probabilities": {
            "home": round(float(prob_home_win), 4),
            "away": round(float(prob_away_win), 4),
        },
    }


def backtest_et():
    """Leave-one-tournament-out backtest for extra time prediction."""
    knockout, X_et, y_et, X_pen, y_pen, y_pen_win, dfs = build_et_dataset()
    df_m = dfs["matches"]
    years = sorted(knockout["tournament_year"].unique())

    et_results = []
    pen_results = []

    for holdout_year in years:
        train_mask = knockout["tournament_year"] != holdout_year
        test_mask = knockout["tournament_year"] == holdout_year

        X_train = X_et[train_mask]
        y_train = y_et[train_mask]

        model = train_et_model(X_train, y_train)
        if model is None:
            continue

        X_test = X_et[test_mask]
        y_test = y_et[test_mask]
        if len(X_test) == 0:
            continue

        preds = model.predict_proba(X_test)[:, 1]
        pred_class = (preds >= 0.15).astype(int)

        acc = float((pred_class == y_test).mean())
        tp = ((pred_class == 1) & (y_test == 1)).sum()
        fp = ((pred_class == 1) & (y_test == 0)).sum()
        fn = ((pred_class == 0) & (y_test == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-10)

        et_results.append({
            "tournament_year": int(holdout_year),
            "n_matches": int(len(y_test)),
            "n_actual_et": int(y_test.sum()),
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "avg_prob": round(float(preds.mean()), 4),
        })

        # Penalty outcome backtest on ET matches only
        pen_mask = (knockout["tournament_year"] == holdout_year) & (knockout["extra_time"] == 1)
        if pen_mask.sum() > 0 and len(X_pen) > 0:
            pen_train_mask = knockout["tournament_year"] != holdout_year
            pen_X_train = X_et[pen_train_mask & (knockout["extra_time"] == 1)]
            pen_y_train = y_pen[pen_train_mask[knockout["extra_time"] == 1].values] if len(y_pen) > 0 else np.array([])
            pen_X_test = X_et[pen_mask]
            pen_y_test = y_pen[pen_mask[knockout["extra_time"] == 1].values] if len(y_pen) > 0 and len(pen_mask) > 0 else np.array([])

            if len(pen_X_train) >= 5 and len(pen_y_train) > 0 and len(pen_y_test) > 0:
                pen_model = train_penalty_model(pen_X_train, pen_y_train)
                if pen_model is not None:
                    pen_preds = pen_model.predict_proba(pen_X_test)[:, 1]
                    pen_results.append({
                        "tournament_year": int(holdout_year),
                        "n_et_matches": int(pen_mask.sum()),
                        "n_actual_penalties": int(pen_y_test.sum()),
                        "avg_pen_prob": round(float(pen_preds.mean()), 4),
                    })

    if len(et_results) == 0:
        return {"et_backtest": {"status": "no_results"}, "penalty_backtest": None}

    all_preds = np.concatenate([np.full(r["n_matches"], r["avg_prob"]) for r in et_results])
    all_actuals = np.concatenate([
        np.array([1] * r["n_actual_et"] + [0] * (r["n_matches"] - r["n_actual_et"]))
        for r in et_results
    ])

    overall_n = sum(r["n_matches"] for r in et_results)
    overall_et = sum(r["n_actual_et"] for r in et_results)
    overall_acc = sum(r["accuracy"] * r["n_matches"] for r in et_results) / overall_n if overall_n > 0 else 0

    return {
        "et_backtest": {
            "overall": {
                "n_matches": overall_n,
                "n_extra_time": overall_et,
                "et_rate": round(overall_et / overall_n, 4) if overall_n > 0 else 0,
                "accuracy": round(float(overall_acc), 4),
            },
            "per_tournament": et_results,
            "status": "ok",
        },
        "penalty_backtest": {
            "overall": {
                "n_tournaments": len(pen_results),
                "n_et_matches": sum(r["n_et_matches"] for r in pen_results) if pen_results else 0,
            },
            "per_tournament": pen_results,
        } if pen_results else None,
    }


def run():
    """Full pipeline: backtest, report, sample prediction."""
    print("[ET] Building extra time dataset...")
    knockout, X_et, y_et, X_pen, y_pen, y_pen_win, dfs = build_et_dataset()
    print(f"  Knockout matches: {len(knockout)}, ET: {y_et.sum()} ({y_et.mean()*100:.1f}%)")

    print("[ET] Training extra time model...")
    et_model = train_et_model(X_et, y_et)
    if et_model is not None:
        train_acc = (et_model.predict(X_et) == y_et).mean()
        print(f"  Training accuracy: {train_acc:.4f}")

    print("[ET] Running backtest...")
    bt = backtest_et()
    o = bt["et_backtest"]["overall"]
    print(f"  ET rate: {o['et_rate']:.2%}, Accuracy: {o['accuracy']:.4f}")

    print("[ET] Training penalty shootout model...")
    pen_model = train_penalty_model(X_pen, y_pen) if len(X_pen) > 0 else None
    if pen_model is not None:
        print(f"  Penalty model trained ({len(X_pen)} samples)")

    print("[ET] Simulating fatigue for match 1...")
    fat = simulate_fatigue(dfs, 1, extra_time=True)
    if "error" not in fat:
        avg_fat = np.mean([f["total_fatigue"] for f in fat])
        avg_pen = np.mean([f["penalty_ability"] for f in fat])
        n_high_fat = sum(1 for f in fat if f["total_fatigue"] > 0.8)
        print(f"  Avg total fatigue: {avg_fat:.3f}, high-fatigue players: {n_high_fat}/{len(fat)}")
        print(f"  Avg penalty ability: {avg_pen:.2f}")

    print("[ET] Simulating bench depth for match 1...")
    bench = simulate_bench_depth(dfs, 1)
    for team, data in bench.items():
        print(f"  {data['team_name']}: bench={data['n_bench_available']}, "
              f"avg_form={data['avg_bench_form']}, depth_score={data['bench_depth_score']}")

    print("[ET] Simulating penalty shootout for match 1...")
    pen_sim = simulate_penalty_shootout(dfs, 1)
    print(f"  {pen_sim['home_team']} win: {pen_sim['home_win_probability']:.1%}, "
          f"{pen_sim['away_team']} win: {pen_sim['away_win_probability']:.1%}")

    print("\n[ET] Sample prediction: Brazil vs Argentina, Final 2026:")
    pred = predict_et("Brazil", "Argentina", "Final", 2026)
    print(f"  Extra time probability: {pred['extra_time_probability']:.1%}")
    print(f"  ET outcome given draw: home wins ET {pred['extra_time_outcome_given_draw']['home_wins_in_et']:.1%}, "
          f"away {pred['extra_time_outcome_given_draw']['away_wins_in_et']:.1%}, "
          f"penalties {pred['extra_time_outcome_given_draw']['goes_to_penalties']:.1%}")
    print(f"  Penalty: home {pred['penalty_shootout']['home_win_probability']:.1%}, "
          f"away {pred['penalty_shootout']['away_win_probability']:.1%}")
    print(f"  Overall: home {pred['overall_win_probabilities']['home']:.1%}, "
          f"away {pred['overall_win_probabilities']['away']:.1%}")

    imp = {}
    if et_model is not None:
        imp = {ET_FEATURES[i]: round(float(et_model.feature_importances_[i]), 4)
                for i in range(len(ET_FEATURES))}
    top_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)

    report = {
        "model": "XGBoost extra time & penalty predictor",
        "features": ET_FEATURES,
        "n_knockout_matches": len(knockout),
        "n_extra_time": int(y_et.sum()),
        "n_penalty_shootouts": int(y_pen.sum()) if len(y_pen) > 0 else 0,
        "backtest": bt,
        "feature_importance": dict(top_imp),
        "sample_prediction": pred,
        "sample_fatigue": {
            "avg_total_fatigue": round(float(avg_fat), 4),
            "high_fatigue_count": n_high_fat,
            "total_players": len(fat),
            "avg_penalty_ability": round(float(avg_pen), 2),
        },
        "sample_bench_depth": {
            team: {
                "avg_bench_form": data["avg_bench_form"],
                "n_bench_available": data["n_bench_available"],
                "bench_depth_score": data["bench_depth_score"],
            }
            for team, data in bench.items()
        },
        "sample_penalty_simulation": {
            "home_team": pen_sim["home_team"],
            "away_team": pen_sim["away_team"],
            "home_win_probability": pen_sim["home_win_probability"],
            "away_win_probability": pen_sim["away_win_probability"],
        },
    }

    report_path = DATA_DIR.parent.parent / "reports" / "extratime_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[ET] Report saved -> {report_path}")

    return report


if __name__ == "__main__":
    run()
