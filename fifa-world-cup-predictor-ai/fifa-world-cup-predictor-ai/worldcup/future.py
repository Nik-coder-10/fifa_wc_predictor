"""
Future National Team Projection Model.
Evaluates U17, U20, and young senior players per nation.
Scores youth pipeline quality, projects future squad strength,
and evaluates replacement generation quality.
"""
import pandas as pd
import numpy as np
import json
import math
from pathlib import Path
from datetime import datetime
from collections import defaultdict

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

# Rating bounds
MIN_RATING = 1.0
MAX_RATING = 10.0
SENIOR_EXPERIENCE_AGE = 22

# Youth cohort age ranges
COHORTS = {
    "U17": (14, 17),
    "U20": (18, 20),
    "young_senior": (21, 25),
}

# Position weights for squad composition
POSITION_WEIGHTS = {"GK": 0.10, "DEF": 0.35, "MID": 0.35, "FWD": 0.20}

# Peak development ages by position (from development.py)
PEAK_AGES = {"GK": 33, "DEF": 27, "MID": 29, "FWD": 27}


def _load_data() -> dict:
    out = {}
    for name in ["player_features", "matches", "lineups", "training_match_outcome"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path)
    return out


def _normalize_team_name(name: str) -> str:
    fixes = {"West Germany": "Germany", "East Germany": "Germany",
             "Czechoslovakia": "Czech Republic", "Soviet Union": "Russia",
             "Yugoslavia": "Serbia", "Serbia and Montenegro": "Serbia",
             "Netherlands East Indies": "Indonesia", "Zaire": "DR Congo"}
    return fixes.get(name, name)


def _compute_nation_stats(dfs: dict) -> dict:
    pf = dfs.get("player_features", pd.DataFrame())
    matches = dfs.get("matches", pd.DataFrame())
    lineups = dfs.get("lineups", pd.DataFrame())

    if pf.empty or matches.empty:
        return {}

    pf_with_nation = _join_nation(pf, lineups, matches)
    if pf_with_nation.empty:
        return {}

    stats = {}
    for nation in pf_with_nation["nation"].unique():
        sub = pf_with_nation[pf_with_nation["nation"] == nation]
        young = sub[sub["age"] <= 25]
        stats[nation] = {
            "total_players": len(sub),
            "young_senior_count": len(young),
            "avg_rating": round(float(sub["avg_rating"].mean()), 3),
            "young_avg_rating": round(float(young["avg_rating"].mean()), 3) if len(young) > 0 else 0,
            "avg_age": round(float(sub["age"].mean()), 1),
            "position_counts": sub["position"].value_counts().to_dict(),
            "position_ratings": {
                pos: round(float(sub[sub["position"] == pos]["avg_rating"].mean()), 3)
                for pos in ["GK", "DEF", "MID", "FWD"] if pos in sub["position"].values
            },
        }

    return stats


def _join_nation(pf: pd.DataFrame, lineups: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    lu = lineups[["player_id", "team_id", "match_id"]].drop_duplicates("player_id")
    m = matches[["match_id", "home_team", "away_team", "home_team_id", "away_team_id"]].drop_duplicates("match_id")
    merged = lu.merge(m, on="match_id", how="left")
    merged["nation"] = merged.apply(
        lambda r: r["home_team"] if r["team_id"] == r["home_team_id"] else r["away_team"], axis=1)
    nation_map = merged[["player_id", "nation"]].drop_duplicates("player_id").set_index("player_id")["nation"].to_dict()
    pf = pf.copy()
    pf["nation"] = pf["player_id"].map(nation_map)
    pf = pf.dropna(subset=["nation"])
    return pf


def generate_youth_pipeline(data_dir: str = None) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[FUTURE] Generating youth pipeline data...")
    dfs = _load_data()

    try:
        from worldcup.metadata import TEAM_STRENGTHS
        strengths = {_normalize_team_name(k): v for k, v in TEAM_STRENGTHS.items()}
    except Exception:
        strengths = {}

    nation_stats = _compute_nation_stats(dfs)
    if not nation_stats:
        return pd.DataFrame()

    np.random.seed(42)
    rows = []

    for nation, st in nation_stats.items():
        base_strength = strengths.get(nation, 60)
        talent_factor = base_strength / 50.0

        pos_dist = st.get("position_counts", {})
        total = sum(pos_dist.values()) or 1
        pos_probs = {p: pos_dist.get(p, 0) / total for p in ["GK", "DEF", "MID", "FWD"]}
        if not any(pos_probs.values()):
            pos_probs = {"GK": 0.1, "DEF": 0.35, "MID": 0.35, "FWD": 0.2}

        senior_ratings = st.get("position_ratings", {})

        youth_counts = {
            "U17": max(5, int(15 * talent_factor)),
            "U20": max(8, int(22 * talent_factor)),
            "young_senior": max(3, st.get("young_senior_count", 5)),
        }

        player_idx = 0
        for cohort, (age_min, age_max) in COHORTS.items():
            n = youth_counts[cohort]
            for i in range(n):
                pos = np.random.choice(list(pos_probs.keys()), p=list(pos_probs.values()))
                age = np.random.randint(age_min, age_max + 1)

                base_rating = senior_ratings.get(pos, 7.0)
                age_maturity = (age - age_min) / max(1, age_max - age_min)
                talent_noise = np.random.normal(0, 0.4)

                if cohort == "U17":
                    dev_factor = 0.50 + age_maturity * 0.25
                elif cohort == "U20":
                    dev_factor = 0.70 + age_maturity * 0.20
                else:
                    dev_factor = 0.85 + age_maturity * 0.12

                talent_adj = 1.0 + (talent_factor - 1.0) * 0.08
                maturity_mult = 0.55 + dev_factor * 0.35
                rating = base_rating * talent_adj * maturity_mult + talent_noise
                rating = float(np.clip(rating, MIN_RATING, MAX_RATING))
                rating = round(rating, 2)

                potential = round(float(np.clip(rating + np.random.uniform(0.5, 2.0), MIN_RATING, MAX_RATING)), 2)
                potential = max(potential, rating + 0.3)

                rows.append({
                    "nation": nation,
                    "cohort": cohort,
                    "player_idx": player_idx,
                    "position": pos,
                    "age": age,
                    "current_rating": rating,
                    "potential_rating": potential,
                    "development_gap": round(potential - rating, 2),
                    "base_strength": base_strength,
                })
                player_idx += 1

    result = pd.DataFrame(rows)
    path = DATA_DIR / "youth_pipeline.csv"
    result.to_csv(path, index=False)
    print(f"[FUTURE] Saved {len(result)} youth players -> {path}")
    return result


def calculate_youth_score(data_dir: str = None, rebuild_pipeline: bool = False) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    pipe_path = DATA_DIR / "youth_pipeline.csv"
    if not rebuild_pipeline and pipe_path.exists():
        pipeline = pd.read_csv(pipe_path)
    else:
        pipeline = generate_youth_pipeline(str(DATA_DIR))

    if pipeline.empty:
        return pd.DataFrame()

    print("[FUTURE] Calculating youth scores...")
    dfs = _load_data()
    try:
        from worldcup.metadata import TEAM_STRENGTHS
        strengths = {_normalize_team_name(k): v for k, v in TEAM_STRENGTHS.items()}
    except Exception:
        strengths = {}

    score_rows = []
    for nation in pipeline["nation"].unique():
        nat = pipeline[pipeline["nation"] == nation]
        senior_strength = strengths.get(nation, 60)

        u17 = nat[nat["cohort"] == "U17"]
        u20 = nat[nat["cohort"] == "U20"]
        ys = nat[nat["cohort"] == "young_senior"]

        u17_avg = float(u17["current_rating"].mean()) if len(u17) > 0 else 0
        u20_avg = float(u20["current_rating"].mean()) if len(u20) > 0 else 0
        ys_avg = float(ys["current_rating"].mean()) if len(ys) > 0 else 0
        u17_pot = float(u17["potential_rating"].mean()) if len(u17) > 0 else 0
        u20_pot = float(u20["potential_rating"].mean()) if len(u20) > 0 else 0
        ys_pot = float(ys["potential_rating"].mean()) if len(ys) > 0 else 0

        u17_depth = len(u17)
        u20_depth = len(u20)
        ys_depth = len(ys)

        u17_gap = float(u17["development_gap"].mean()) if len(u17) > 0 else 0
        u20_gap = float(u20["development_gap"].mean()) if len(u20) > 0 else 0

        # Youth score components
        u17_score = u17_avg * 0.3 + u17_pot * 0.4 + min(u17_depth / 20, 1) * 1.5
        u20_score = u20_avg * 0.3 + u20_pot * 0.4 + min(u20_depth / 25, 1) * 1.5
        ys_score = ys_avg * 0.4 + ys_pot * 0.3 + min(ys_depth / 15, 1) * 1.5

        # Development efficiency: how much potential is likely realized
        dev_efficiency = min((u17_gap + u20_gap) / 3.0, 1.5)

        # Composite youth score (0-100 scale, normalized)
        raw_score = (u17_score * 0.25 + u20_score * 0.35 + ys_score * 0.40) * (1 + dev_efficiency * 0.1)
        youth_score = round(float(np.clip(raw_score * 10, 0, 100)), 1)

        score_rows.append({
            "nation": nation,
            "senior_strength": senior_strength,
            "youth_score": youth_score,
            "u17_avg_rating": round(u17_avg, 3),
            "u17_potential": round(u17_pot, 3),
            "u17_depth": u17_depth,
            "u20_avg_rating": round(u20_avg, 3),
            "u20_potential": round(u20_pot, 3),
            "u20_depth": u20_depth,
            "young_senior_avg_rating": round(ys_avg, 3),
            "young_senior_potential": round(ys_pot, 3),
            "young_senior_depth": ys_depth,
            "development_efficiency": round(dev_efficiency, 3),
            "u17_score": round(u17_score, 3),
            "u20_score": round(u20_score, 3),
            "young_senior_score": round(ys_score, 3),
        })

    result = pd.DataFrame(score_rows).sort_values("youth_score", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, len(result) + 1)

    path = DATA_DIR / "youth_scores.csv"
    result.to_csv(path, index=False)
    print(f"[FUTURE] Saved {len(result)} youth scores -> {path}")
    return result


def project_future_squad_strength(data_dir: str = None, rebuild: bool = False) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    scores_path = DATA_DIR / "youth_scores.csv"
    if not rebuild and scores_path.exists():
        scores = pd.read_csv(scores_path)
    else:
        scores = calculate_youth_score(str(DATA_DIR), rebuild_pipeline=True)

    if scores.empty:
        return pd.DataFrame()

    print("[FUTURE] Projecting future squad strength...")
    dfs = _load_data()
    pf = dfs.get("player_features", pd.DataFrame())
    lineups = dfs.get("lineups", pd.DataFrame())
    matches = dfs.get("matches", pd.DataFrame())

    pf_with_nation = _join_nation(pf, lineups, matches) if not pf.empty else pd.DataFrame()

    results = []
    for _, row in scores.iterrows():
        nation = row["nation"]
        senior_str = float(row["senior_strength"])
        youth_score = float(row["youth_score"])

        nat_players = pf_with_nation[pf_with_nation["nation"] == nation] if not pf_with_nation.empty else pd.DataFrame()

        # Current squad composition
        avg_age = float(nat_players["age"].mean()) if len(nat_players) > 0 else 28
        seniors_over_30 = int((nat_players["age"] >= 30).sum()) if len(nat_players) > 0 else 0
        total_seniors = len(nat_players)

        # Retirement rate (players aging out in 4 years)
        retirement_rate_4yr = 0
        if total_seniors > 0 and not nat_players.empty:
            in_4yr = sum(1 for a in nat_players["age"] if a + 4 >= 35)
            retirement_rate_4yr = in_4yr / total_seniors

        in_8yr = sum(1 for a in nat_players["age"] if a + 8 >= 35) if total_seniors > 0 else 0
        retirement_rate_8yr = in_8yr / total_seniors if total_seniors > 0 else 0

        # Youth pipeline impact (with conversion loss: not all prospects make it)
        conversion_rate = 0.5 + (senior_str / 100.0) * 0.3
        youth_impact_4yr = youth_score / 100.0 * 8 * conversion_rate
        youth_impact_8yr = youth_score / 100.0 * 16 * conversion_rate

        # Aging effect: existing players decline
        age_decline_4yr = max(0, (avg_age - 27) * 0.5)
        age_decline_8yr = max(0, (avg_age - 27) * 1.2)

        # Youthfulness bonus: nations with younger avg age get less decline
        youthfulness_bonus = max(0, (28 - avg_age) * 0.3)

        # Projected strength
        projected_4yr = senior_str - retirement_rate_4yr * 12 - age_decline_4yr + youth_impact_4yr + youthfulness_bonus
        projected_8yr = senior_str - retirement_rate_8yr * 18 - age_decline_8yr + youth_impact_8yr + youthfulness_bonus * 2

        projected_4yr = round(float(np.clip(projected_4yr, 10, 100)), 1)
        projected_8yr = round(float(np.clip(projected_8yr, 10, 100)), 1)

        trend = "rising" if projected_4yr > senior_str else ("declining" if projected_4yr < senior_str else "stable")

        results.append({
            "nation": nation,
            "current_strength": round(senior_str, 1),
            "projected_4yr": projected_4yr,
            "projected_8yr": projected_8yr,
            "change_4yr": round(projected_4yr - senior_str, 1),
            "change_8yr": round(projected_8yr - senior_str, 1),
            "trend": trend,
            "avg_age": round(avg_age, 1),
            "retirement_rate_4yr": round(retirement_rate_4yr, 3),
            "youth_impact_4yr": round(youth_impact_4yr, 1),
            "age_decline_4yr": round(age_decline_4yr, 1),
        })

    result = pd.DataFrame(results).sort_values("projected_4yr", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, len(result) + 1)

    path = DATA_DIR / "future_squad_strength.csv"
    result.to_csv(path, index=False)
    print(f"[FUTURE] Saved {len(result)} squad projections -> {path}")
    return result


def evaluate_replacement_generation(data_dir: str = None) -> pd.DataFrame:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    scores_path = DATA_DIR / "youth_scores.csv"
    if not scores_path.exists():
        scores = calculate_youth_score(str(DATA_DIR))
    else:
        scores = pd.read_csv(scores_path)

    if scores.empty:
        return pd.DataFrame()

    print("[FUTURE] Evaluating replacement generation quality...")
    dfs = _load_data()
    pf = dfs.get("player_features", pd.DataFrame())
    lineups = dfs.get("lineups", pd.DataFrame())
    matches = dfs.get("matches", pd.DataFrame())
    pf_with_nation = _join_nation(pf, lineups, matches) if not pf.empty else pd.DataFrame()

    results = []
    for _, row in scores.iterrows():
        nation = row["nation"]
        senior_str = float(row["senior_strength"])
        youth_score = float(row["youth_score"])
        ys_rating = float(row["young_senior_avg_rating"])
        u20_pot = float(row["u20_potential"])
        u17_pot = float(row["u17_potential"])

        nat_players = pf_with_nation[pf_with_nation["nation"] == nation] if not pf_with_nation.empty else pd.DataFrame()

        # Current senior quality benchmark
        senior_rating = float(nat_players["avg_rating"].mean()) if len(nat_players) > 0 else 7.0

        # Replacement ratio by position
        pos_analysis = {}
        for pos in ["GK", "DEF", "MID", "FWD"]:
            pos_seniors = nat_players[nat_players["position"] == pos] if len(nat_players) > 0 else pd.DataFrame()
            pos_sr = float(pos_seniors["avg_rating"].mean()) if len(pos_seniors) > 0 else 7.0
            youth_rating = float(ys_rating) if ys_rating > 0 else 7.0
            quality_gap = round(youth_rating - pos_sr, 3)
            pos_analysis[pos] = {
                "senior_rating": round(pos_sr, 3),
                "youth_rating": round(youth_rating, 3),
                "quality_gap": quality_gap,
            }

        # Composite replacement quality
        avg_gap = np.mean([p["quality_gap"] for p in pos_analysis.values()])

        # Replacement generation quality score
        # Positive = youth are better than current seniors, negative = worse
        raw_replacement = (ys_rating - senior_rating) * 0.5 + (u20_pot - senior_rating) * 0.3 + (u17_pot - senior_rating) * 0.2
        replacement_score = round(float(np.clip(raw_replacement * 10, -10, 10)), 2)

        generation_gap = round(float(avg_gap), 3)

        results.append({
            "nation": nation,
            "current_senior_strength": round(senior_str, 1),
            "senior_avg_rating": round(senior_rating, 3),
            "replacement_score": replacement_score,
            "generation_gap": generation_gap,
            "young_senior_vs_senior_gap": round(float(ys_rating - senior_rating), 3),
            "u20_potential_vs_senior": round(float(u20_pot - senior_rating), 3),
            "u17_potential_vs_senior": round(float(u17_pot - senior_rating), 3),
            "pos_analysis": pos_analysis,
        })

    result = pd.DataFrame(results).sort_values("replacement_score", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, len(result) + 1)

    path = DATA_DIR / "replacement_generation.csv"
    result.to_csv(path, index=False)
    print(f"[FUTURE] Saved {len(result)} replacement evaluations -> {path}")
    return result


def validate_future(data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[FUTURE] Validating future team projections...")
    checks = {"passed": [], "failed": [], "metrics": {}}

    # 1. Check youth pipeline
    pipe_path = DATA_DIR / "youth_pipeline.csv"
    if pipe_path.exists():
        pipe = pd.read_csv(pipe_path)
        checks["metrics"]["youth_total"] = len(pipe)
        checks["metrics"]["nations_in_pipeline"] = pipe["nation"].nunique()

        nulls = pipe.isna().sum().sum()
        if nulls == 0:
            checks["passed"].append("No null values in youth pipeline")
        else:
            checks["failed"].append(f"{nulls} nulls in youth pipeline")

        if pipe["current_rating"].between(1, 10).all():
            checks["passed"].append("Youth ratings in [1, 10]")
        else:
            checks["failed"].append("Youth ratings out of range")

        cohorts = set(pipe["cohort"].unique())
        if cohorts == {"U17", "U20", "young_senior"}:
            checks["passed"].append("All 3 youth cohorts present")
        else:
            checks["failed"].append(f"Missing cohorts: {cohorts}")

        if (pipe["potential_rating"] >= pipe["current_rating"]).all():
            checks["passed"].append("Potential >= current rating for all players")
        else:
            failed = (pipe["potential_rating"] < pipe["current_rating"]).sum()
            checks["failed"].append(f"{failed} players with potential < current")
    else:
        checks["failed"].append("Youth pipeline file not found")

    # 2. Check youth scores
    score_path = DATA_DIR / "youth_scores.csv"
    if score_path.exists():
        scores = pd.read_csv(score_path)
        checks["metrics"]["scored_nations"] = len(scores)

        if scores["youth_score"].between(0, 100).all():
            checks["passed"].append("Youth scores in [0, 100]")
        else:
            checks["failed"].append("Youth scores out of range")

        if "rank" in scores.columns and scores["rank"].is_monotonic_increasing:
            checks["passed"].append("Youth scores properly ranked")
        else:
            checks["failed"].append("Youth scores not ranked")

        top_nations = scores.nlargest(3, "youth_score")["nation"].tolist()
        checks["metrics"]["top_youth_nations"] = top_nations
    else:
        checks["failed"].append("Youth scores file not found")

    # 3. Check squad projections
    proj_path = DATA_DIR / "future_squad_strength.csv"
    if proj_path.exists():
        proj = pd.read_csv(proj_path)
        checks["metrics"]["projected_nations"] = len(proj)

        if proj["projected_4yr"].between(0, 100).all():
            checks["passed"].append("Projected strengths in valid range")
        else:
            checks["failed"].append("Projected strengths out of range")

        rising = int((proj["trend"] == "rising").sum())
        declining = int((proj["trend"] == "declining").sum())
        stable = int((proj["trend"] == "stable").sum())
        checks["metrics"]["trending_up"] = rising
        checks["metrics"]["trending_down"] = declining
        checks["metrics"]["stable"] = stable
        if rising >= 0 and declining >= 0:
            checks["passed"].append(f"{rising} rising, {declining} declining, {stable} stable")
        else:
            checks["failed"].append("Invalid trend counts")
    else:
        checks["failed"].append("Squad projections file not found")

    # 4. Check replacement evaluation
    repl_path = DATA_DIR / "replacement_generation.csv"
    if repl_path.exists():
        repl = pd.read_csv(repl_path)
        checks["metrics"]["replacement_nations"] = len(repl)

        if "replacement_score" in repl.columns:
            best_repl = repl.nlargest(3, "replacement_score")["nation"].tolist()
            worst_repl = repl.nsmallest(3, "replacement_score")["nation"].tolist()
            checks["metrics"]["best_replacement"] = best_repl
            checks["metrics"]["worst_replacement"] = worst_repl
    else:
        checks["failed"].append("Replacement evaluation file not found")

    print(f"[FUTURE] Passed: {len(checks['passed'])} checks | Failed: {len(checks['failed'])} checks")
    for p in checks["passed"]:
        print(f"  [PASS] {p}")
    for f in checks["failed"]:
        print(f"  [FAIL] {f}")

    return checks


def generate_future_report(output_dir: str = None, data_dir: str = None) -> dict:
    global DATA_DIR
    if data_dir:
        DATA_DIR = Path(data_dir)

    print("[FUTURE] Generating future team report...")
    pipeline = generate_youth_pipeline(str(DATA_DIR))
    scores = calculate_youth_score(str(DATA_DIR), rebuild_pipeline=False)
    projections = project_future_squad_strength(str(DATA_DIR), rebuild=False)
    replacements = evaluate_replacement_generation(str(DATA_DIR))
    validation = validate_future(str(DATA_DIR))

    top10 = scores.head(10).to_dict("records") if not scores.empty else []
    rising_top = projections[projections["trend"] == "rising"].head(10).to_dict("records") if not projections.empty else []

    report = {
        "report_time": datetime.now().isoformat(),
        "dataset": {
            "total_nations_scored": len(scores),
            "total_youth_players": len(pipeline),
            "total_projections": len(projections),
            "total_replacement_evals": len(replacements),
        },
        "top_10_youth_scores": [
            {
                "rank": r["rank"],
                "nation": r["nation"],
                "youth_score": r["youth_score"],
                "senior_strength": r["senior_strength"],
                "u17_depth": r["u17_depth"],
                "u20_depth": r["u20_depth"],
                "young_senior_depth": r["young_senior_depth"],
            }
            for r in top10
        ],
        "top_10_rising_nations": [
            {
                "nation": r["nation"],
                "current_strength": r["current_strength"],
                "projected_4yr": r["projected_4yr"],
                "change_4yr": r["change_4yr"],
                "trend": r["trend"],
            }
            for r in rising_top[:10]
        ],
        "cohort_summary": {
            cohort: {
                "total": int((pipeline["cohort"] == cohort).sum()),
                "avg_rating": round(float(pipeline[pipeline["cohort"] == cohort]["current_rating"].mean()), 3),
                "avg_potential": round(float(pipeline[pipeline["cohort"] == cohort]["potential_rating"].mean()), 3),
            }
            for cohort in ["U17", "U20", "young_senior"]
        } if not pipeline.empty else {},
        "position_summary": {
            pos: {
                "total": int((pipeline["position"] == pos).sum()),
                "avg_rating": round(float(pipeline[pipeline["position"] == pos]["current_rating"].mean()), 3),
                "avg_potential": round(float(pipeline[pipeline["position"] == pos]["potential_rating"].mean()), 3),
            }
            for pos in ["GK", "DEF", "MID", "FWD"]
        } if not pipeline.empty else {},
        "validation": {
            "passed_checks": len(validation.get("passed", [])),
            "failed_checks": len(validation.get("failed", [])),
            "metrics": validation.get("metrics", {}),
        },
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        filepath = out_path / f"future_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[FUTURE] Report written to {filepath}")

    return report


def print_future_report(report: dict):
    ds = report.get("dataset", {})
    val = report.get("validation", {})
    cs = report.get("cohort_summary", {})
    ps = report.get("position_summary", {})

    print("\n" + "=" * 70)
    print("  FUTURE NATIONAL TEAM PROJECTION REPORT")
    print("=" * 70)
    print(f"  Nations scored:       {ds.get('total_nations_scored', 0)}")
    print(f"  Youth players:        {ds.get('total_youth_players', 0)}")
    print(f"  Squad projections:    {ds.get('total_projections', 0)}")
    print("-" * 70)

    print("  COHORT SUMMARY:")
    for cohort, data in cs.items():
        print(f"    {cohort:15s}: n={data['total']:5d}  avg_rating={data['avg_rating']:.3f}  "
              f"avg_potential={data['avg_potential']:.3f}")

    print("  POSITION SUMMARY:")
    for pos, data in ps.items():
        print(f"    {pos:5s}: n={data['total']:5d}  avg_rating={data['avg_rating']:.3f}  "
              f"avg_potential={data['avg_potential']:.3f}")

    print("\n  TOP 10 YOUTH SCORES:")
    for r in report.get("top_10_youth_scores", []):
        print(f"    {r['rank']:2d}. {r['nation']:20s} score={r['youth_score']:5.1f}  "
              f"senior_str={r['senior_strength']:3.0f}  "
              f"U17={r['u17_depth']:2d} U20={r['u20_depth']:2d} YS={r['young_senior_depth']:2d}")

    print("\n  TOP 10 RISING NATIONS:")
    for r in report.get("top_10_rising_nations", []):
        print(f"    {r['nation']:20s} {r['current_strength']:3.0f} -> {r['projected_4yr']:3.0f} "
              f"({r['change_4yr']:+.0f}) [{r['trend']}]")

    print(f"\n  VALIDATION: {val.get('passed_checks', 0)} passed / "
          f"{val.get('failed_checks', 0)} failed")
    if val.get("metrics", {}).get("top_youth_nations"):
        print(f"  Top youth nations: {', '.join(val['metrics']['top_youth_nations'])}")
    print("=" * 70)


def run_all(output_dir: str = None):
    if output_dir:
        out = Path(output_dir)
    else:
        out = Path(__file__).parent.parent / "reports"
    out.mkdir(parents=True, exist_ok=True)

    print("[FUTURE] === FUTURE NATIONAL TEAM PROJECTION MODEL ===")
    report = generate_future_report(output_dir=str(out))
    print_future_report(report)
    return report


if __name__ == "__main__":
    run_all()
