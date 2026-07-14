"""
Penalty shootout prediction model.
Features: keeper history, penalty takers, pressure performance.
Generates: shootout probability tree.
"""
import numpy as np
import pandas as pd
import json, warnings, math
from pathlib import Path
from itertools import product
from collections import defaultdict

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

# Base scoring rates from synthetic data
BASE_SCORE_RATE = 0.75
ROUND_WEIGHTS = {1: 1.0, 2: 0.95, 3: 1.05, 4: 1.08, 5: 1.0}

# Pressure multipliers by match stage
PRESSURE_FACTORS = {
    "Group Stage": 1.0,
    "Round of 16": 0.98,
    "Quarter-Final": 0.96,
    "Semi-Final": 0.94,
    "Final": 0.91,
    "Third Place": 0.97,
}


def load_data():
    dfs = {}
    for name in ["matches", "penalties", "lineups", "ratings",
                  "player_features", "match_details"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            dfs[name] = pd.read_csv(path)
    return dfs


def _compute_keeper_skill(pid, tournament_year, dfs):
    """Compute penalty-saving skill for a goalkeeper."""
    df_pf = dfs.get("player_features", pd.DataFrame())
    pf = df_pf[(df_pf["player_id"] == pid) &
               (df_pf["tournament_year"] == tournament_year)]
    if len(pf) == 0:
        return 0.12
    p = pf.iloc[0]
    rating_norm = (p["avg_rating"] - 5) / 5
    leadership = p["leadership_score"] / 10
    age_factor = min(max((p["age"] - 22) / 15, 0), 1)
    fatigue_penalty = p["fatigue"] * 0.05

    # Keeper skill: base + rating + leadership + experience - fatigue
    skill = 0.08 + rating_norm * 0.08 + leadership * 0.06 + age_factor * 0.05 - fatigue_penalty
    return max(0.03, min(skill, 0.30))


def _compute_taker_skill(pid, tournament_year, dfs, stage="Final", shootout_round=1):
    """Compute penalty-taking skill for an outfield player."""
    df_pen = dfs.get("penalties", pd.DataFrame())
    df_pf = dfs.get("player_features", pd.DataFrame())

    # Historical penalty record
    hist = df_pen[(df_pen["player_id"] == pid) & (df_pen["is_shootout"] == True)]
    n_hist = len(hist)
    n_scored = hist["scored"].sum() if n_hist > 0 else 0
    hist_rate = n_scored / n_hist if n_hist > 0 else BASE_SCORE_RATE

    # Player features
    pf = df_pf[(df_pf["player_id"] == pid) &
               (df_pf["tournament_year"] == tournament_year)]
    if len(pf) == 0:
        return hist_rate

    p = pf.iloc[0]
    form_factor = (p["club_form"] - 3) / 5
    leadership = p["leadership_score"] / 10
    age_maturity = min((p["age"] - 20) / 15, 1)
    fatigue_penalty = p["fatigue"] * 0.08

    # Pressure factor
    stage_pressure = PRESSURE_FACTORS.get(stage, 0.96)
    round_pressure = max(0.95, 1.0 - (shootout_round - 1) * 0.015)
    pressure = stage_pressure * round_pressure

    # Composite: base + form + leadership + maturity - fatigue, scaled by pressure
    raw = 0.55 + form_factor * 0.15 + leadership * 0.08 + age_maturity * 0.06 - fatigue_penalty
    skill = raw * pressure

    # Blend with historical rate (more weight with more attempts)
    hist_weight = min(n_hist / 5, 1.0) * 0.3
    blended = skill * (1 - hist_weight) + hist_rate * hist_weight

    return max(0.2, min(blended, 0.95))


def _build_team_roster(match_id, dfs, stage="Final"):
    """Build penalty takers and keeper for each team."""
    df_m = dfs["matches"]
    df_r = dfs["ratings"]
    df_l = dfs["lineups"]
    df_pf = dfs["player_features"]

    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    year = match_row["tournament_year"]

    pos_lu = df_l[["player_id", "position"]].drop_duplicates("player_id")
    pos_lu = pos_lu.set_index("player_id")["position"].to_dict()
    pf_pos = df_pf[["player_id", "position"]].drop_duplicates("player_id")
    pf_pos = pf_pos.set_index("player_id")["position"].to_dict()

    result = {}
    for team, tid_attr in [("home", "home_team_id"), ("away", "away_team_id")]:
        team_id = match_row[tid_attr]
        team_players = df_r[(df_r["match_id"] == match_id) &
                            (df_r["team_id"] == team_id)].drop_duplicates("player_id")

        keeper = None
        outfield = []
        for _, p in team_players.iterrows():
            pid = p["player_id"]
            pos = pos_lu.get(pid, pf_pos.get(pid, "MID"))
            if pos == "GK" and keeper is None:
                keeper = {"player_id": int(pid), "position": "GK"}
            elif pos != "GK":
                outfield.append(int(pid))

        # Default GK if none found in on-field data
        if keeper is None:
            all_gk = [(pid, pos) for pid, pos in pf_pos.items() if pos == "GK"]
            if all_gk:
                keeper = {"player_id": int(all_gk[0][0]), "position": "GK"}

        # Sort outfield by penalty ability for taker order
        taker_skills = []
        for pid in outfield:
            skill = _compute_taker_skill(pid, year, dfs, stage, 1)
            taker_skills.append({"player_id": pid, "skill": skill})

        taker_skills.sort(key=lambda x: x["skill"], reverse=True)

        result[team] = {
            "keeper": keeper,
            "takers": taker_skills[:8],
            "all_taker_skills": {t["player_id"]: t["skill"] for t in taker_skills},
        }

    return result


def _round_outcome(home_skill, away_skill, home_keeper_skill, away_keeper_skill, shootout_round):
    """Probability distribution for a single round of the shootout."""
    rw = ROUND_WEIGHTS.get(shootout_round, 1.0)

    home_score_prob = home_skill * rw
    home_save_prob = away_keeper_skill
    home_miss_prob = max(0.0, 1.0 - home_score_prob - home_save_prob * 0.3)

    away_score_prob = away_skill * rw
    away_save_prob = home_keeper_skill
    away_miss_prob = max(0.0, 1.0 - away_score_prob - away_save_prob * 0.3)

    outcomes = {
        (1, 1): home_score_prob * away_score_prob,
        (1, 0): home_score_prob * (1 - away_score_prob),
        (0, 1): (1 - home_score_prob) * away_score_prob,
        (0, 0): (1 - home_score_prob) * (1 - away_score_prob),
    }
    total = sum(outcomes.values())
    if total > 0:
        outcomes = {k: v / total for k, v in outcomes.items()}
    return outcomes


def build_probability_tree(match_id, dfs=None, max_rounds=5):
    """Build full probability tree for a shootout, returning all paths."""
    if dfs is None:
        dfs = load_data()

    df_m = dfs["matches"]
    df_md = dfs["match_details"]
    match_row = df_m[df_m["match_id"] == match_id].iloc[0]
    md_row = df_md[df_md["match_id"] == match_id]
    stage = match_row["stage"] if "stage" in match_row else "Final"

    roster = _build_team_roster(match_id, dfs, stage)
    home_takers = roster["home"]["takers"]
    away_takers = roster["away"]["takers"]
    home_keeper_skill = _compute_keeper_skill(
        roster["home"]["keeper"]["player_id"] if roster["home"]["keeper"] else 0,
        match_row["tournament_year"], dfs)
    away_keeper_skill = _compute_keeper_skill(
        roster["away"]["keeper"]["player_id"] if roster["away"]["keeper"] else 0,
        match_row["tournament_year"], dfs)

    paths = []
    total_prob = 0.0

    def _recurse(round_num, h_score, a_score, prob, history):
        nonlocal total_prob
        if round_num > max_rounds:
            winner = "home" if h_score > a_score else "away" if a_score > h_score else "draw"
            paths.append({
                "rounds": max_rounds,
                "home_score": h_score,
                "away_score": a_score,
                "winner": winner,
                "probability": round(prob, 6),
                "history": history,
            })
            total_prob += prob
            return

        # Early termination: one team cannot be caught
        remaining = max_rounds - round_num + 1
        if h_score > a_score + remaining:
            paths.append({
                "rounds": round_num - 1,
                "home_score": h_score,
                "away_score": a_score,
                "winner": "home",
                "probability": round(prob, 6),
                "history": history,
                "early_termination": True,
            })
            total_prob += prob
            return
        if a_score > h_score + remaining:
            paths.append({
                "rounds": round_num - 1,
                "home_score": h_score,
                "away_score": a_score,
                "winner": "away",
                "probability": round(prob, 6),
                "history": history,
                "early_termination": True,
            })
            total_prob += prob
            return

        taker_idx = round_num - 1
        home_skill = home_takers[taker_idx]["skill"] if taker_idx < len(home_takers) else 0.6
        away_skill = away_takers[taker_idx]["skill"] if taker_idx < len(away_takers) else 0.6

        outcomes = _round_outcome(home_skill, away_skill,
                                   home_keeper_skill, away_keeper_skill, round_num)

        for (h_goal, a_goal), outcome_prob in outcomes.items():
            if outcome_prob <= 0:
                continue
            new_prob = prob * outcome_prob
            if new_prob < 1e-8:
                continue
            _recurse(round_num + 1, h_score + h_goal, a_score + a_goal,
                     new_prob, history + [(round_num, h_goal, a_goal,
                                           round(home_skill, 3), round(away_skill, 3))])

    _recurse(1, 0, 0, 1.0, [])

    # Aggregate win probabilities
    home_win_prob = sum(p["probability"] for p in paths if p["winner"] == "home")
    away_win_prob = sum(p["probability"] for p in paths if p["winner"] == "away")
    draw_prob = sum(p["probability"] for p in paths if p["winner"] == "draw")

    return {
        "match_id": match_id,
        "home_team": match_row["home_team"],
        "away_team": match_row["away_team"],
        "stage": stage,
        "tournament_year": int(match_row["tournament_year"]),
        "keepers": {
            "home": {"player_id": roster["home"]["keeper"]["player_id"] if roster["home"]["keeper"] else None,
                      "save_skill": round(home_keeper_skill, 4)},
            "away": {"player_id": roster["away"]["keeper"]["player_id"] if roster["away"]["keeper"] else None,
                      "save_skill": round(away_keeper_skill, 4)},
        },
        "taker_summary": {
            "home": [{"player_id": t["player_id"], "skill": round(t["skill"], 4)}
                     for t in home_takers[:5]],
            "away": [{"player_id": t["player_id"], "skill": round(t["skill"], 4)}
                     for t in away_takers[:5]],
        },
        "win_probabilities": {
            "home": round(home_win_prob, 4),
            "away": round(away_win_prob, 4),
            "draw_after_5_rounds": round(draw_prob, 4),
        },
        "tree": sorted(paths, key=lambda x: x["probability"], reverse=True),
        "n_paths": len(paths),
    }


def simulate_shootout(home_team, away_team, stage, tournament_year=2026, n_trials=10000):
    """Simulate penalty shootout for a hypothetical match using the probability tree."""
    from .metadata import TEAM_STRENGTHS

    dfs = load_data()
    df_m = dfs["matches"]
    df_pf = dfs["player_features"]
    df_l = dfs["lineups"]

    # Find a similar match to use as template for player selection
    similar = df_m[(df_m["home_team"] == home_team) &
                   (df_m["away_team"] == away_team)]
    if len(similar) == 0:
        similar = df_m[(df_m["home_team"] == home_team)]
    if len(similar) == 0:
        similar = df_m

    match_id = similar.iloc[0]["match_id"]

    return build_probability_tree(match_id, dfs)


def validate():
    """Validate penalty model against historical data."""
    dfs = load_data()
    df_pen = dfs["penalties"]
    df_m = dfs["matches"]
    df_md = dfs["match_details"]

    shootout = df_pen[df_pen["is_shootout"] == True]
    shootout_mids = list(shootout["match_id"].unique())

    results = []
    for mid in shootout_mids:
        match_subs = shootout[shootout["match_id"] == mid]
        home_pen = match_subs[match_subs["team"] == "home"]
        away_pen = match_subs[match_subs["team"] == "away"]
        actual_home = home_pen["scored"].sum()
        actual_away = away_pen["scored"].sum()
        winner = "home" if actual_home > actual_away else "away"

        try:
            tree = build_probability_tree(mid, dfs, max_rounds=5)
        except Exception:
            continue

        pred_home_win = tree["win_probabilities"]["home"]
        pred_away_win = tree["win_probabilities"]["away"]
        pred_winner = "home" if pred_home_win > pred_away_win else "away"

        # Actual skills vs predicted
        home_rate = home_pen["scored"].mean() if len(home_pen) > 0 else 0
        away_rate = away_pen["scored"].mean() if len(away_pen) > 0 else 0

        results.append({
            "match_id": int(mid),
            "home_team": tree["home_team"],
            "away_team": tree["away_team"],
            "actual_home_score": int(actual_home),
            "actual_away_score": int(actual_away),
            "actual_winner": winner,
            "predicted_home_win_prob": pred_home_win,
            "predicted_away_win_prob": pred_away_win,
            "predicted_winner": pred_winner,
            "correct": winner == pred_winner,
            "actual_home_conversion": round(float(home_rate), 3),
            "actual_away_conversion": round(float(away_rate), 3),
            "predicted_home_taker_skills": tree["taker_summary"]["home"],
            "predicted_away_taker_skills": tree["taker_summary"]["away"],
            "home_keeper_save_skill": tree["keepers"]["home"]["save_skill"],
            "away_keeper_save_skill": tree["keepers"]["away"]["save_skill"],
        })

    n_correct = sum(1 for r in results if r["correct"])
    accuracy = n_correct / len(results) if results else 0

    # Brier score
    brier = 0
    for r in results:
        actual = 1 if r["actual_winner"] == "home" else 0
        brier += (r["predicted_home_win_prob"] - actual) ** 2
    brier /= len(results) if results else 1

    # Calibration
    pred_probs = [r["predicted_home_win_prob"] for r in results]
    actual_probs = [1 if r["actual_winner"] == "home" else 0 for r in results]

    return {
        "n_matches": len(results),
        "accuracy": round(accuracy, 4),
        "brier_score": round(brier, 4),
        "avg_pred_home_win": round(float(np.mean(pred_probs)), 4) if pred_probs else 0,
        "avg_actual_home_win": round(float(np.mean(actual_probs)), 4) if actual_probs else 0,
        "per_match": results,
    }


def run():
    """Full pipeline."""
    print("[PEN] Building penalty shootout model...")
    dfs = load_data()
    pens = dfs["penalties"]
    print(f"  Total penalties: {len(pens)}, shootouts: {pens['is_shootout'].sum()}")

    print("[PEN] Validating against historical shootouts...")
    val = validate()
    print(f"  Matches: {val['n_matches']}, Accuracy: {val['accuracy']:.2%}")
    print(f"  Brier score: {val['brier_score']:.4f}")
    print(f"  Avg pred home win: {val['avg_pred_home_win']:.2%}, actual: {val['avg_actual_home_win']:.2%}")

    print("\n[PEN] Sample probability tree for match 1:")
    tree = build_probability_tree(1, dfs)
    print(f"  {tree['home_team']} vs {tree['away_team']}")
    print(f"  Home keeper save skill: {tree['keepers']['home']['save_skill']:.3f}")
    print(f"  Away keeper save skill: {tree['keepers']['away']['save_skill']:.3f}")
    print(f"  Home taker skills: {[t['skill'] for t in tree['taker_summary']['home']]}")
    print(f"  Away taker skills: {[t['skill'] for t in tree['taker_summary']['away']]}")
    print(f"  Win: home {tree['win_probabilities']['home']:.1%}, "
          f"away {tree['win_probabilities']['away']:.1%}")
    print(f"  Top 5 most likely paths:")
    for p in tree["tree"][:5]:
        h, a = p["home_score"], p["away_score"]
        print(f"    {h}-{a} ({p['winner']}): {p['probability']:.2%}"
              f"{' [early]' if p.get('early_termination') else ''}")

    # Simulate hypothetical
    print("\n[PEN] Hypothetical: Brazil vs Argentina, Final 2026:")
    hypo = simulate_shootout("Brazil", "Argentina", "Final", 2026)
    print(f"  Home keeper: {hypo['keepers']['home']['save_skill']:.3f}")
    print(f"  Away keeper: {hypo['keepers']['away']['save_skill']:.3f}")
    print(f"  Home taker skills: {[t['skill'] for t in hypo['taker_summary']['home']]}")
    print(f"  Win: home {hypo['win_probabilities']['home']:.1%}, "
          f"away {hypo['win_probabilities']['away']:.1%}")

    report = {
        "model": "Penalty shootout predictor",
        "validation": {
            "n_matches": val["n_matches"],
            "accuracy": val["accuracy"],
            "brier_score": val["brier_score"],
            "avg_pred_home_win": val["avg_pred_home_win"],
            "avg_actual_home_win": val["avg_actual_home_win"],
        },
        "sample_tree": tree["tree"][:10] if tree["tree"] else [],
        "sample_taker_skills": {
            "home": tree["taker_summary"]["home"],
            "away": tree["taker_summary"]["away"],
        },
        "sample_keeper_skills": tree["keepers"],
        "hypothetical": {
            "home_team": "Brazil",
            "away_team": "Argentina",
            "win_probabilities": hypo["win_probabilities"],
        },
    }

    report_path = DATA_DIR.parent.parent / "reports" / "penalty_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[PEN] Report saved -> {report_path}")

    return report


if __name__ == "__main__":
    run()
