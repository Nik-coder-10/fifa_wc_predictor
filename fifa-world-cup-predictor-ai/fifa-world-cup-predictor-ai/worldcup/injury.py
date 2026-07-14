"""
Injury Risk Model for FIFA World Cup Predictor AI.
Generates injury events, engineers risk features, trains
availability probability and reinjury probability models,
backtests across tournaments, and produces evaluation reports.
"""
import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

INJURY_TYPES = {
    "muscle": {"prob": 0.35, "muscle_group": True, "recovery": (3, 21)},
    "hamstring": {"prob": 0.20, "muscle_group": True, "recovery": (7, 42)},
    "ligament": {"prob": 0.15, "muscle_group": False, "recovery": (14, 90)},
    "concussion": {"prob": 0.10, "muscle_group": False, "recovery": (3, 14)},
    "fracture": {"prob": 0.10, "muscle_group": False, "recovery": (28, 120)},
    "ankle_sprain": {"prob": 0.10, "muscle_group": False, "recovery": (5, 28)},
}

SEVERITY_RECOVERY = {"minor": (1, 7), "moderate": (8, 28), "severe": (29, 90)}
SEVERITY_WEIGHTS = {"minor": 1, "moderate": 2, "severe": 3}
_POSITION_INJURY_RISK = {"GK": 1.0, "DEF": 1.3, "MID": 1.7, "FWD": 2.0}


def _load_data() -> dict:
    out = {}
    for name in ["matches", "lineups", "ratings", "player_features", "cards", "substitutions"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path)
    return out


def _compute_fixture_congestion(matches: pd.DataFrame) -> dict:
    congestion = {}
    for year in matches["tournament_year"].unique():
        yr = matches[matches["tournament_year"] == year]
        all_teams = set(yr["home_team"]).union(set(yr["away_team"]))
        for team in all_teams:
            team_matches = ((yr["home_team"] == team) | (yr["away_team"] == team)).sum()
            congestion[(year, team)] = round(team_matches / 3.0, 2)
    return congestion


def _get_tournament_duration(year: int) -> int:
    return {
        1930: 20, 1934: 16, 1938: 18, 1950: 24, 1954: 18,
        1958: 20, 1962: 18, 1966: 22, 1970: 21, 1974: 25,
        1978: 25, 1982: 29, 1986: 31, 1990: 31, 1994: 31,
        1998: 33, 2002: 31, 2006: 31, 2010: 31, 2014: 32,
        2018: 32, 2022: 29,
    }.get(year, 30)


def _get_match_days(matches: pd.DataFrame) -> dict:
    days = {}
    for year in matches["tournament_year"].unique():
        yr = matches[matches["tournament_year"] == year].sort_values("match_id")
        for i, (_, row) in enumerate(yr.iterrows()):
            days[(year, row["match_id"])] = i
    return days


def _build_player_team_lookup(lineups: pd.DataFrame, matches: pd.DataFrame) -> dict:
    lookup = {}
    for _, lu in lineups.iterrows():
        pid = int(lu["player_id"])
        mid = int(lu["match_id"])
        tid = int(lu["team_id"])
        mrow = matches[matches["match_id"] == mid]
        if mrow.empty:
            continue
        m = mrow.iloc[0]
        year = int(m["tournament_year"])
        team = m["home_team"] if tid == int(m["home_team_id"]) else m["away_team"]
        lookup[(pid, year)] = team
    return lookup


def _build_player_jersey_lookup(lineups: pd.DataFrame) -> dict:
    jersey = {}
    for _, lu in lineups.iterrows():
        pid = int(lu["player_id"])
        jn = int(lu["jersey_number"])
        jersey[pid] = jn
    return jersey


def generate_injury_events(data_dir: str = None) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[INJURY] Loading data...")
    dfs = _load_data()
    matches = dfs.get("matches", pd.DataFrame())
    lineups = dfs.get("lineups", pd.DataFrame())
    player_features = dfs.get("player_features", pd.DataFrame())

    if matches.empty or lineups.empty:
        print("[INJURY] Insufficient data!")
        return pd.DataFrame()

    print("[INJURY] Generating injury events...")
    congestion = _compute_fixture_congestion(matches)
    pos_lookup = lineups[["player_id", "position"]].drop_duplicates("player_id")
    pos_lookup = pos_lookup.set_index("player_id")["position"].to_dict()
    match_days_map = _get_match_days(matches)
    team_lookup = _build_player_team_lookup(lineups, matches)
    jersey_lookup = _build_player_jersey_lookup(lineups)

    np.random.seed(42)
    events = []
    for year in sorted(matches["tournament_year"].unique()):
        yr = player_features[player_features["tournament_year"] == year]
        if yr.empty:
            continue
        yr_matches = matches[matches["tournament_year"] == year]
        dur = _get_tournament_duration(year)

        for _, player in yr.iterrows():
            pid = int(player["player_id"])
            pos = pos_lookup.get(pid, "MID")
            age = float(player["age"])
            minutes = float(player["minutes_played"])
            prev_injury = float(player.get("injury_history", 0))
            team = team_lookup.get((pid, year), "")
            fix_cong = congestion.get((year, team), 1.0) if team else 1.0
            jersey = jersey_lookup.get(pid, 0)

            base_risk = _POSITION_INJURY_RISK.get(pos, 1.5)
            age_factor = max(0, (age - 22) / 20)
            minute_factor = minutes / 500.0
            cong_factor = fix_cong / 3.0
            prev_factor = prev_injury / 10.0

            injury_prob = (base_risk * 0.15 + age_factor * 0.20 +
                           minute_factor * 0.25 + cong_factor * 0.20 + prev_factor * 0.20)
            injury_prob = min(injury_prob, 0.7)

            n_injuries = np.random.poisson(injury_prob)
            n_injuries = min(n_injuries, 3)

            if n_injuries == 0:
                continue

            for i in range(n_injuries):
                injury_type = np.random.choice(
                    list(INJURY_TYPES.keys()),
                    p=[v["prob"] for v in INJURY_TYPES.values()]
                )
                severity = np.random.choice(["minor", "moderate", "severe"], p=[0.50, 0.30, 0.20])
                rec_min, rec_max = SEVERITY_RECOVERY[severity]
                recovery_days = int(np.random.randint(rec_min, rec_max + 1))
                if injury_type in ("muscle", "hamstring"):
                    recovery_days = int(recovery_days * np.random.uniform(1.0, 1.3))

                if len(yr_matches) > 0:
                    match_idx = min(len(yr_matches) - 1,
                                    int(len(yr_matches) * (i + 1) / (n_injuries + 1)))
                    match_row = yr_matches.iloc[match_idx]
                    match_id = int(match_row["match_id"])
                else:
                    match_id = int(yr_matches.iloc[0]["match_id"]) if len(yr_matches) > 0 else 0

                minute = int(np.random.randint(15, 90))
                match_day = match_days_map.get((year, match_id), 0)
                recovery_until = min(match_day + recovery_days, dur)

                events.append({
                    "player_id": pid,
                    "tournament_year": year,
                    "match_id": match_id,
                    "injury_type": injury_type,
                    "is_muscle_injury": 1 if INJURY_TYPES[injury_type]["muscle_group"] else 0,
                    "severity": severity,
                    "severity_weight": SEVERITY_WEIGHTS[severity],
                    "recovery_days": recovery_days,
                    "minute": minute,
                    "match_day": match_day,
                    "recovery_until_day": recovery_until,
                    "recovery_complete_before_end": 1 if recovery_until <= dur else 0,
                    "age": age,
                    "position": pos,
                    "fixture_congestion": fix_cong,
                    "minutes_in_tournament": minutes,
                    "nation": team if team else "",
                    "jersey": jersey,
                })

    result = pd.DataFrame(events)
    if result.empty:
        return result

    path = DATA_DIR / "injury_events.csv"
    result.to_csv(path, index=False)
    print(f"[INJURY] Saved {len(result)} injury events -> {path}")
    return result


def engineer_injury_features(data_dir: str = None, rebuild_events: bool = False) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    events_path = DATA_DIR / "injury_events.csv"
    if not rebuild_events and events_path.exists():
        events = pd.read_csv(events_path)
    else:
        events = generate_injury_events(str(DATA_DIR))

    features_path = DATA_DIR / "player_features.csv"
    if not features_path.exists():
        print("[INJURY] No player_features.csv found!")
        return pd.DataFrame()

    player_features = pd.read_csv(features_path)
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    lineups = pd.read_csv(DATA_DIR / "lineups.csv")
    congestion = _compute_fixture_congestion(matches)

    print("[INJURY] Engineering injury risk features...")
    all_years = sorted(matches["tournament_year"].unique())
    team_lookup = _build_player_team_lookup(lineups, matches)
    jersey_lookup = _build_player_jersey_lookup(lineups)

    events = events.reset_index(drop=True) if not events.empty else events
    player_features = player_features.reset_index(drop=True)

    pf_player_years = player_features[["player_id", "tournament_year", "position",
                                        "age", "minutes_played", "injury_history"]].copy()
    pf_player_years.columns = ["player_id", "tournament_year", "position",
                                "age", "minutes_played", "injury_history_score"]

    if not events.empty:
        curr_inj = events.groupby(["player_id", "tournament_year"]).agg(
            n_curr_injuries=("recovery_days", "count"),
            curr_severity_sum=("severity_weight", "sum"),
            total_recovery=("recovery_days", "sum"),
            has_muscle_curr=("is_muscle_injury", "sum"),
        ).reset_index()

        pf_player_years["nation"] = pf_player_years.apply(
            lambda r: team_lookup.get((int(r["player_id"]), int(r["tournament_year"])), ""), axis=1)
        pf_player_years["jersey"] = pf_player_years["player_id"].map(jersey_lookup).fillna(0).astype(int)
        pf_player_years["persistent_key"] = pf_player_years["nation"] + "_" + pf_player_years["jersey"].astype(str) + "_" + pf_player_years["position"]

        events["nation"] = events["nation"].fillna("")
        events["jersey"] = events["jersey"].fillna(0).astype(int)
        events["persistent_key"] = events["nation"] + "_" + events["jersey"].astype(str) + "_" + events["position"]

        prev_agg = []
        for _, row in pf_player_years.iterrows():
            key = row["persistent_key"]
            year = int(row["tournament_year"])
            pkey_mask = events["persistent_key"] == key
            prev = events[pkey_mask & (events["tournament_year"] < year)]
            curr = events[pkey_mask & (events["tournament_year"] == year)]
            prev_agg.append({
                "prev_injuries": len(prev),
                "prev_muscle": int(prev["is_muscle_injury"].sum()) if len(prev) > 0 else 0,
                "avg_recovery": round(float(prev["recovery_days"].mean()), 1) if len(prev) > 0 else 0.0,
                "max_severity": int(prev["severity_weight"].max()) if len(prev) > 0 else 0,
                "last_injury_year": int(prev["tournament_year"].max()) if len(prev) > 0 else None,
            })

        prev_df = pd.DataFrame(prev_agg)
        for col in ["prev_injuries", "prev_muscle", "avg_recovery", "max_severity"]:
            pf_player_years[col] = prev_df[col].values
        pf_player_years["last_injury_year"] = prev_df["last_injury_year"].values

        pf_player_years["days_since_last"] = pf_player_years.apply(
            lambda r: (int(r["tournament_year"]) - int(r["last_injury_year"])) * 365
            if pd.notna(r["last_injury_year"]) else 0, axis=1)

        curr_agg = events.groupby(["player_id", "tournament_year"]).agg(
            n_curr_injuries=("recovery_days", "count"),
            curr_severity_sum=("severity_weight", "sum"),
            total_recovery=("recovery_days", "sum"),
            has_muscle_curr=("is_muscle_injury", "sum"),
        ).reset_index()
        pf_player_years = pf_player_years.merge(
            curr_agg, on=["player_id", "tournament_year"], how="left")
        for c in ["n_curr_injuries", "curr_severity_sum", "total_recovery", "has_muscle_curr"]:
            pf_player_years[c] = pf_player_years[c].fillna(0).astype(int)
    else:
        pf_player_years["prev_injuries"] = 0
        pf_player_years["prev_muscle"] = 0
        pf_player_years["avg_recovery"] = 0.0
        pf_player_years["max_severity"] = 0
        pf_player_years["last_injury_year"] = None
        pf_player_years["days_since_last"] = 0
        pf_player_years["n_curr_injuries"] = 0
        pf_player_years["curr_severity_sum"] = 0
        pf_player_years["total_recovery"] = 0
        pf_player_years["has_muscle_curr"] = 0

    pf_player_years["has_curr_injury"] = (pf_player_years["n_curr_injuries"] > 0).astype(int)

    pf_player_years["fixture_congestion"] = pf_player_years.apply(
        lambda r: congestion.get(
            (int(r["tournament_year"]), team_lookup.get((int(r["player_id"]), int(r["tournament_year"])), "")), 1.0),
        axis=1)

    pf_player_years["tourn_dur"] = pf_player_years["tournament_year"].apply(_get_tournament_duration)
    pf_player_years["matches_unavailable"] = pf_player_years.apply(
        lambda r: min(r["total_recovery"] / 3.0, r["tourn_dur"] / 3.0)
        if r["has_curr_injury"] else 0.0, axis=1)

    pf_player_years["availability_probability"] = pf_player_years.apply(
        lambda r: max(0.0, min(1.0, round(
            1.0 - r["matches_unavailable"] / (r["tourn_dur"] / 3.0 + 1), 4)))
        if r["has_curr_injury"] else 1.0, axis=1)

    pf_player_years["reinjury_risk"] = (
        ((pf_player_years["prev_injuries"] > 0) & (pf_player_years["has_curr_injury"] == 1)) |
        ((pf_player_years["prev_injuries"] >= 2) & (pf_player_years["has_curr_injury"] == 1))
    ).astype(int)

    result = pf_player_years[[
        "player_id", "tournament_year", "position",
        "age", "minutes_played", "injury_history_score",
        "fixture_congestion", "prev_injuries", "prev_muscle",
        "avg_recovery", "max_severity", "days_since_last",
        "n_curr_injuries", "curr_severity_sum",
        "has_curr_injury", "availability_probability", "reinjury_risk",
    ]].copy()

    result.columns = [
        "player_id", "tournament_year", "position",
        "age", "minutes_played", "injury_history_score",
        "fixture_congestion", "previous_injuries", "previous_muscle_injuries",
        "avg_recovery_days", "max_previous_severity", "days_since_last_injury",
        "current_tournament_injuries", "current_severity_sum",
        "has_curr_injury", "availability_probability", "reinjury_risk",
    ]

    path = DATA_DIR / "injury_features.csv"
    result.to_csv(path, index=False)
    print(f"[INJURY] Saved {len(result)} rows -> {path}")
    return result


def train_injury_models(df: pd.DataFrame = None, data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    if df is None:
        path = DATA_DIR / "injury_features.csv"
        if path.exists():
            df = pd.read_csv(path)
        else:
            df = engineer_injury_features(str(DATA_DIR))

    if df.empty:
        print("[INJURY] No data!")
        return {}

    print("[INJURY] Training injury risk models...")
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                                 accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

    feature_cols = [
        "age", "minutes_played", "injury_history_score", "fixture_congestion",
        "previous_injuries", "previous_muscle_injuries", "avg_recovery_days",
        "max_previous_severity", "days_since_last_injury",
    ]
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].fillna(0)

    models = {}

    if "availability_probability" in df.columns:
        y_avail = df["availability_probability"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_avail, test_size=0.2, random_state=42)

        rf_avail = RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1)
        rf_avail.fit(X_train, y_train)
        y_pred = rf_avail.predict(X_test)

        models["availability"] = {
            "model": rf_avail,
            "metrics": {
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
                "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
                "r2": round(float(r2_score(y_test, y_pred)), 4),
            },
            "feature_names": available,
            "feature_importance": [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in zip(available, rf_avail.feature_importances_)
            ],
            "test_size": len(X_test),
            "train_size": len(X_train),
        }
        models["availability"]["feature_importance"].sort(key=lambda x: x["importance"], reverse=True)

        rf_avail_full = RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1)
        rf_avail_full.fit(X, y_avail)
        models["availability"]["model_full"] = rf_avail_full

    if "reinjury_risk" in df.columns:
        y_reinj = df["reinjury_risk"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_reinj, test_size=0.2, random_state=42, stratify=y_reinj)

        rf_reinj = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced")
        rf_reinj.fit(X_train, y_train)
        y_pred = rf_reinj.predict(X_test)
        y_prob = rf_reinj.predict_proba(X_test)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
        try:
            if y_prob.shape[1] > 1:
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_prob[:, 1])), 4)
        except Exception:
            metrics["roc_auc"] = None

        models["reinjury"] = {
            "model": rf_reinj,
            "metrics": metrics,
            "feature_names": available,
            "feature_importance": [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in zip(available, rf_reinj.feature_importances_)
            ],
            "test_size": len(X_test),
            "train_size": len(X_train),
            "class_distribution": {
                "no_reinjury": int((y_reinj == 0).sum()),
                "reinjury": int((y_reinj == 1).sum()),
            },
        }
        models["reinjury"]["feature_importance"].sort(key=lambda x: x["importance"], reverse=True)

        rf_reinj_full = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced")
        rf_reinj_full.fit(X, y_reinj)
        models["reinjury"]["model_full"] = rf_reinj_full

    print(f"[INJURY] Models trained: {list(models.keys())}")
    return models


def backtest_injury_model(data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    path = DATA_DIR / "injury_features.csv"
    if not path.exists():
        df = engineer_injury_features(str(DATA_DIR))
    else:
        df = pd.read_csv(path)

    if df.empty:
        return {}

    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                                 accuracy_score, precision_score, recall_score, f1_score)

    feature_cols = [
        "age", "minutes_played", "injury_history_score", "fixture_congestion",
        "previous_injuries", "previous_muscle_injuries", "avg_recovery_days",
        "max_previous_severity", "days_since_last_injury",
    ]
    available = [c for c in feature_cols if c in df.columns]

    all_years = sorted(df["tournament_year"].unique())
    folds = []

    for split_year in all_years:
        train_years = [y for y in all_years if y < split_year]
        if not train_years or split_year < 1938:
            continue

        train_df = df[df["tournament_year"].isin(train_years)]
        test_df = df[df["tournament_year"] == split_year]

        if len(train_df) < 50 or len(test_df) < 10:
            continue

        X_train = train_df[available].fillna(0)
        y_train_avail = train_df["availability_probability"]
        y_train_reinj = train_df["reinjury_risk"]
        X_test = test_df[available].fillna(0)
        y_test_avail = test_df["availability_probability"]
        y_test_reinj = test_df["reinjury_risk"]

        fold = {"fold": len(folds) + 1, "test_year": split_year,
                "train_size": len(train_df), "test_size": len(test_df)}

        rf_a = RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1)
        rf_a.fit(X_train, y_train_avail)
        y_pred_a = rf_a.predict(X_test)
        fold["availability"] = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test_avail, y_pred_a))), 4),
            "mae": round(float(mean_absolute_error(y_test_avail, y_pred_a)), 4),
            "r2": round(float(r2_score(y_test_avail, y_pred_a)), 4),
        }

        rf_r = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced")
        rf_r.fit(X_train, y_train_reinj)
        y_pred_r = rf_r.predict(X_test)
        fold["reinjury"] = {
            "accuracy": round(float(accuracy_score(y_test_reinj, y_pred_r)), 4),
            "precision": round(float(precision_score(y_test_reinj, y_pred_r, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test_reinj, y_pred_r, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test_reinj, y_pred_r, zero_division=0)), 4),
        }

        folds.append(fold)

    if not folds:
        return {"folds": [], "summary": {}}

    avail_keys = ["rmse", "mae", "r2"]
    reinj_keys = ["accuracy", "precision", "recall", "f1"]
    avail_metrics = {k: [f["availability"][k] for f in folds] for k in avail_keys}
    reinj_metrics = {k: [f["reinjury"][k] for f in folds] for k in reinj_keys}

    summary = {
        "n_folds": len(folds),
        "years_tested": [f["test_year"] for f in folds],
        "availability": {
            "avg_rmse": round(float(np.mean(avail_metrics["rmse"])), 4),
            "avg_mae": round(float(np.mean(avail_metrics["mae"])), 4),
            "avg_r2": round(float(np.mean(avail_metrics["r2"])), 4),
            "std_rmse": round(float(np.std(avail_metrics["rmse"])), 4),
        },
        "reinjury": {
            "avg_accuracy": round(float(np.mean(reinj_metrics["accuracy"])), 4),
            "avg_precision": round(float(np.mean(reinj_metrics["precision"])), 4),
            "avg_recall": round(float(np.mean(reinj_metrics["recall"])), 4),
            "avg_f1": round(float(np.mean(reinj_metrics["f1"])), 4),
            "std_f1": round(float(np.std(reinj_metrics["f1"])), 4),
        },
    }

    return {"folds": folds, "summary": summary}


def generate_injury_report(output_dir: str = None, data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[INJURY] Generating injury risk report...")
    df = engineer_injury_features(str(DATA_DIR))
    models = train_injury_models(df, str(DATA_DIR))
    backtest = backtest_injury_model(str(DATA_DIR))

    events_path = DATA_DIR / "injury_events.csv"
    events = pd.read_csv(events_path) if events_path.exists() else pd.DataFrame()

    report = {
        "report_time": datetime.now().isoformat(),
        "dataset": {
            "total_players": int(df["player_id"].nunique()),
            "total_rows": len(df),
            "tournaments_covered": sorted(df["tournament_year"].unique().tolist()),
            "total_injury_events": len(events),
            "players_with_previous_injuries": int((df["previous_injuries"] > 0).sum()),
            "players_with_reinjury": int((df["reinjury_risk"] == 1).sum()),
        },
        "availability_model": {
            "test_metrics": models.get("availability", {}).get("metrics", {}),
            "feature_importance": models.get("availability", {}).get("feature_importance", []),
            "top_features": [f["feature"] for f in models.get("availability", {}).get("feature_importance", [])[:5]],
        },
        "reinjury_model": {
            "test_metrics": models.get("reinjury", {}).get("metrics", {}),
            "feature_importance": models.get("reinjury", {}).get("feature_importance", []),
            "top_features": [f["feature"] for f in models.get("reinjury", {}).get("feature_importance", [])[:5]],
        },
        "backtest": {
            "n_folds": backtest.get("summary", {}).get("n_folds", 0),
            "years_tested": backtest.get("summary", {}).get("years_tested", []),
            "availability": backtest.get("summary", {}).get("availability", {}),
            "reinjury": backtest.get("summary", {}).get("reinjury", {}),
            "folds": [
                {"fold": f["fold"], "test_year": f["test_year"],
                 "train_size": f["train_size"], "test_size": f["test_size"],
                 "availability": f.get("availability", {}),
                 "reinjury": f.get("reinjury", {})}
                for f in backtest.get("folds", [])
            ],
        },
        "feature_summary": {
            col: {
                "mean": round(float(df[col].mean()), 4),
                "std": round(float(df[col].std()), 4),
                "min": round(float(df[col].min()), 4),
                "max": round(float(df[col].max()), 4),
                "nulls": int(df[col].isna().sum()),
            }
            for col in ["age", "minutes_played", "injury_history_score",
                        "fixture_congestion", "previous_injuries",
                        "previous_muscle_injuries", "avg_recovery_days",
                        "max_previous_severity", "days_since_last_injury",
                        "availability_probability", "reinjury_risk"]
            if col in df.columns
        },
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        filepath = out_path / f"injury_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[INJURY] Report written to {filepath}")

    return report


def print_injury_report(report: dict):
    ds = report.get("dataset", {})
    am = report.get("availability_model", {})
    rm = report.get("reinjury_model", {})
    bt = report.get("backtest", {})

    print("\n" + "=" * 70)
    print("  INJURY RISK MODEL REPORT")
    print("=" * 70)
    print(f"  Total players:       {ds.get('total_players', 0)}")
    print(f"  Feature rows:        {ds.get('total_rows', 0)}")
    print(f"  Tournaments:         {len(ds.get('tournaments_covered', []))}")
    print(f"  Injury events:       {ds.get('total_injury_events', 0)}")
    print(f"  Re-injury cases:     {ds.get('players_with_reinjury', 0)}")
    print("-" * 70)

    av_metrics = am.get("test_metrics", {})
    rf_metrics = rm.get("test_metrics", {})
    print(f"  AVAILABILITY MODEL")
    print(f"    RMSE:   {av_metrics.get('rmse', 'N/A'):>8}")
    print(f"    MAE:    {av_metrics.get('mae', 'N/A'):>8}")
    print(f"    R²:     {av_metrics.get('r2', 'N/A'):>8}")
    print(f"  Top features:")
    for i, fi in enumerate(am.get("feature_importance", [])[:5], 1):
        print(f"    {i}. {fi['feature']:<30s} {fi['importance']:.4f}")

    print(f"\n  REINJURY MODEL")
    print(f"    Accuracy: {rf_metrics.get('accuracy', 'N/A'):>8}")
    print(f"    Precision:{rf_metrics.get('precision', 'N/A'):>8}")
    print(f"    Recall:   {rf_metrics.get('recall', 'N/A'):>8}")
    print(f"    F1:       {rf_metrics.get('f1', 'N/A'):>8}")
    print(f"  Top features:")
    for i, fi in enumerate(rm.get("feature_importance", [])[:5], 1):
        print(f"    {i}. {fi['feature']:<30s} {fi['importance']:.4f}")

    bts = bt.get("availability", {})
    btr = bt.get("reinjury", {})
    print(f"\n  BACKTEST ({bt.get('n_folds', 0)} folds)")
    print(f"    Availability:  avg RMSE={bts.get('avg_rmse', 'N/A')}  "
          f"avg R²={bts.get('avg_r2', 'N/A')}")
    print(f"    Reinjury:      avg F1={btr.get('avg_f1', 'N/A')}  "
          f"avg Precision={btr.get('avg_precision', 'N/A')}")

    folds = bt.get("folds", [])
    if folds:
        print(f"\n  Fold Details:")
        for f in folds:
            av = f.get("availability", {})
            re = f.get("reinjury", {})
            print(f"    Fold {f['fold']}: year={f['test_year']} "
                  f"(train={f['train_size']}, test={f['test_size']})  "
                  f"avail RMSE={av.get('rmse', 'N/A')}  "
                  f"reinj F1={re.get('f1', 'N/A')}")
    print("=" * 70)


def verify_calculations(data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    path = DATA_DIR / "injury_features.csv"
    if not path.exists():
        df = engineer_injury_features(str(DATA_DIR))
    else:
        df = pd.read_csv(path)

    print("[VERIFY] Validating injury model calculations...")
    checks = {"passed": [], "failed": []}

    if df.empty:
        checks["failed"].append("No data to verify")
        return checks

    null_counts = df.isna().sum()
    null_cols = {c: int(null_counts[c]) for c in null_counts.index if null_counts[c] > 0}
    if null_cols:
        checks["failed"].append(f"Null values found: {null_cols}")
    else:
        checks["passed"].append("No null values in any column")

    if "age" in df.columns and df["age"].between(15, 50).all():
        checks["passed"].append("age in [15, 50]")
    else:
        checks["failed"].append("age out of range")

    if "fixture_congestion" in df.columns and (df["fixture_congestion"] > 0).all():
        checks["passed"].append("fixture_congestion > 0")
    else:
        checks["failed"].append("fixture_congestion has zeros")

    if "previous_injuries" in df.columns and (df["previous_injuries"] >= 0).all():
        checks["passed"].append("previous_injuries >= 0")
    else:
        checks["failed"].append("negative previous_injuries")

    if "availability_probability" in df.columns:
        v = df["availability_probability"]
        if v.between(0, 1).all():
            checks["passed"].append("availability_probability in [0, 1]")
        else:
            checks["failed"].append(f"availability_probability range: [{v.min()}, {v.max()}]")

    if "reinjury_risk" in df.columns:
        s = set(df["reinjury_risk"].unique())
        if s.issubset({0, 1}):
            checks["passed"].append("reinjury_risk is binary (0/1)")
        else:
            checks["failed"].append(f"reinjury_risk has invalid values: {s}")

    expected_years = {1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970, 1974,
                      1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022}
    actual_years = set(df["tournament_year"].unique())
    missing = expected_years - actual_years
    if not missing:
        checks["passed"].append("All 22 tournaments covered")
    else:
        checks["failed"].append(f"Missing tournaments: {missing}")

    if "days_since_last_injury" in df.columns and (df["days_since_last_injury"] >= 0).all():
        checks["passed"].append("days_since_last_injury >= 0")
    else:
        checks["failed"].append("negative days_since_last_injury")

    print(f"[VERIFY] Passed: {len(checks['passed'])} checks | Failed: {len(checks['failed'])} checks")
    for p in checks["passed"]:
        print(f"  [PASS] {p}")
    for f in checks["failed"]:
        print(f"  [FAIL] {f}")

    return checks


def run_all(output_dir: str = None):
    if output_dir:
        out = Path(output_dir)
    else:
        out = Path(__file__).parent.parent / "reports"
    out.mkdir(parents=True, exist_ok=True)

    print("[INJURY] === INJURY RISK MODEL PIPELINE ===")
    events = generate_injury_events()
    print(f"[INJURY] Generated {len(events)} injury events")

    features = engineer_injury_features(rebuild_events=False)
    print(f"[INJURY] Engineered features for {len(features)} player-tournaments")

    models = train_injury_models(features)
    print(f"[INJURY] Models: {list(models.keys())}")

    report = generate_injury_report(output_dir=str(out))
    print_injury_report(report)

    checks = verify_calculations()
    return report


if __name__ == "__main__":
    run_all()
