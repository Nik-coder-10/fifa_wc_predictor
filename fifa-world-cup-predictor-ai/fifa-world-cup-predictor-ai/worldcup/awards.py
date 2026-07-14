"""
2026 FIFA World Cup Individual Awards Prediction.
Predicts Golden Boot, Golden Ball, Golden Glove, Best Young Player, and Most Assists
with full probability distributions from simulation data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json, math, sys

BASE = Path(r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai")
DATA = BASE / "data" / "worldcup" / "2026"

# === Real-world birth years for known players (to compute 2026 ages) ===
BIRTH_YEARS = {
    # Germany
    "Musiala": 2003, "Wirtz": 2003, "Kimmich": 1995, "Kroos": 1990,
    "Gundogan": 1990, "Muller": 1989, "Neuer": 1986, "Sane": 1996,
    "Gnabry": 1995, "Havertz": 1999, "Werner": 1996, "Rudiger": 1993,
    "Sule": 1995, "Gosens": 1994, "Hofmann": 1992, "Schlotterbeck": 1999,
    "Raum": 1998, "Goretzka": 1995, "Brandt": 1996, "Trapp": 1990,
    "ter Stegen": 1992, "Leno": 1992, "Kock": 1996,
    # Argentina
    "Messi": 1987, "Di Maria": 1988, "Lautaro": 1997, "Alvarez": 2000,
    "De Paul": 1994, "Paredes": 1994, "Mac Allister": 1998, "Enzo": 2001,
    "Romero": 1998, "Otamendi": 1988, "Molina": 1998, "Tagliafico": 1992,
    "Acuna": 1991, "Martinez": 1992, "Rulli": 1992, "Palacios": 1998,
    "Gomez": 1988, "Correa": 1995, "Dybala": 1993,
    # France
    "Mbappe": 1998, "Griezmann": 1991, "Pogba": 1993, "Kante": 1991,
    "Benzema": 1987, "Varane": 1993, "Lloris": 1986, "Hernandez": 1996,
    "Pavard": 1996, "Kounde": 1998, "Rabiot": 1995, "Tchouameni": 2000,
    "Camavinga": 2002, "Dembele": 1997, "Coman": 1996, "Nkunku": 1997,
    "Giroud": 1986, "Upamecano": 1998, "Saliba": 2001,
    # England
    "Kane": 1993, "Sterling": 1994, "Bellingham": 2003, "Saka": 2001,
    "Foden": 2000, "Rashford": 1997, "Rice": 1999, "Maguire": 1993,
    "Stones": 1994, "Walker": 1990, "Pickford": 1994, "Henderson": 1990,
    "Trippier": 1990, "Alexander-Arnold": 1998, "Mount": 1999,
    # Brazil
    "Neymar": 1992, "Vinicius": 2000, "Raphinha": 1996, "Richarlison": 1997,
    "Casemiro": 1992, "Marquinhos": 1994, "Fabinho": 1993, "Paqueta": 1997,
    "Militao": 1998, "Ederson": 1993, "Alisson": 1992, "Danilo": 1991,
    "Fred": 1993, "Antony": 2000, "Rodrygo": 2001,
    # Spain
    "Pedri": 2002, "Gavi": 2004, "Rodri": 1996, "Olmo": 1998,
    # Netherlands
    "de Jong": 1997, "Gravenberch": 2002, "Cillessen": 1989,
    # Belgium
    "Alderweireld": 1989,
    # Croatia
    "Caleta-Car": 1996,
    # Portugal
    "Neves": 1997, "Fernandes": 1994,
    # Colombia
    "Sanchez": 1996, "Muriel": 1991,
    # Morocco
    "Amrabat": 1996,
    # Senegal
    "Mane": 1992, "Diallo": 2002,
    # Ghana
    "Kudus": 2000,
    # Japan
    "Kamada": 1996, "Endo": 1993, "Minamino": 1995,
    # Poland
    "Lewandowski": 1988, "Zielinski": 1994,
    # Saudi Arabia
    "Al-Shehri": 1992,
    # various
    "Alvarez": 2000, "Carrillo": 1991,
}

# Stage weight multipliers (deeper = more impactful)
STAGE_WEIGHT = {
    "Group Stage": 0.6, "Round of 32": 0.8, "Round of 16": 0.9,
    "Quarter-Final": 1.0, "Semi-Final": 1.2, "Third Place": 0.8, "Final": 1.5
}

# Stage rank for ordering
STAGE_RANK = {s:i for i,s in enumerate([
    "Group Stage","Round of 32","Round of 16","Quarter-Final","Semi-Final","Third Place","Final"
])}

# Real-world positions for known players (overrides synthetic data)
REAL_POSITIONS = {
    # Germany
    "Neuer": "GK", "ter Stegen": "GK", "Trapp": "GK", "Leno": "GK",
    "Muller": "FWD", "Kroos": "MID", "Kimmich": "MID", "Gundogan": "MID",
    "Sane": "FWD", "Gnabry": "FWD", "Havertz": "FWD", "Werner": "FWD",
    "Rudiger": "DEF", "Sule": "DEF", "Gosens": "DEF", "Hofmann": "MID",
    "Schlotterbeck": "DEF", "Raum": "DEF", "Goretzka": "MID", "Brandt": "MID",
    "Musiala": "MID", "Kock": "DEF",
    # Argentina
    "Martinez": "GK", "Rulli": "GK",
    "Messi": "FWD", "Di Maria": "FWD", "Lautaro": "FWD", "Alvarez": "FWD",
    "De Paul": "MID", "Paredes": "MID", "Mac Allister": "MID", "Enzo": "MID",
    "Romero": "DEF", "Otamendi": "DEF", "Molina": "DEF", "Tagliafico": "DEF",
    "Acuna": "DEF", "Palacios": "MID", "Gomez": "FWD", "Correa": "FWD",
    "Dybala": "FWD",
    # France
    "Lloris": "GK", "Areola": "GK", "Maignan": "GK",
    "Mbappe": "FWD", "Griezmann": "FWD", "Pogba": "MID", "Kante": "MID",
    "Benzema": "FWD", "Varane": "DEF", "Hernandez": "DEF", "Pavard": "DEF",
    "Kounde": "DEF", "Rabiot": "MID", "Tchouameni": "MID", "Camavinga": "MID",
    "Dembele": "FWD", "Coman": "FWD", "Nkunku": "FWD", "Giroud": "FWD",
    "Upamecano": "DEF", "Saliba": "DEF",
    # England
    "Pickford": "GK",
    "Kane": "FWD", "Sterling": "FWD", "Bellingham": "MID", "Saka": "MID",
    "Foden": "MID", "Rashford": "FWD", "Rice": "MID", "Maguire": "DEF",
    "Stones": "DEF", "Walker": "DEF", "Henderson": "MID", "Trippier": "DEF",
    "Alexander-Arnold": "DEF", "Mount": "MID",
    # Brazil
    "Ederson": "GK", "Alisson": "GK",
    "Neymar": "FWD", "Vinicius": "FWD", "Raphinha": "FWD", "Richarlison": "FWD",
    "Casemiro": "MID", "Marquinhos": "DEF", "Fabinho": "MID", "Paqueta": "MID",
    "Militao": "DEF", "Danilo": "DEF", "Fred": "MID", "Antony": "FWD",
    "Rodrygo": "FWD",
    # Spain
    "Pedri": "MID", "Gavi": "MID", "Rodri": "MID", "Olmo": "MID",
    # Netherlands
    "de Jong": "MID", "Gravenberch": "MID", "Cillessen": "GK",
    # Belgium
    "Alderweireld": "DEF",
    # Croatia
    "Caleta-Car": "DEF",
    # Portugal
    "Neves": "MID", "Fernandes": "MID",
    # Colombia
    "Sanchez": "DEF", "Muriel": "FWD", "James": "MID",
    # Morocco
    "Amrabat": "MID",
    # Senegal
    "Mane": "FWD", "Diallo": "DEF",
    # Ghana
    "Kudus": "MID", "Baba": "DEF",
    # Japan
    "Kamada": "MID", "Endo": "MID", "Minamino": "FWD",
    # Poland
    "Lewandowski": "FWD", "Zielinski": "MID",
    # Saudi Arabia
    "Al-Shehri": "FWD", "Al-Faraj": "MID", "Al-Muwallad": "FWD",
}


def load_data():
    """Load all 2026 simulation data needed for awards."""
    m = pd.read_csv(DATA / "matches.csv")
    g = pd.read_csv(DATA / "goals.csv")
    r = pd.read_csv(DATA / "ratings.csv")
    l = pd.read_csv(DATA / "lineups.csv")
    md = pd.read_csv(DATA / "match_details.csv") if (DATA / "match_details.csv").exists() else None

    # Team mapping
    t1 = m[["home_team_id","home_team"]].drop_duplicates().rename(columns={"home_team_id":"team_id","home_team":"team"})
    t2 = m[["away_team_id","away_team"]].drop_duplicates().rename(columns={"away_team_id":"team_id","away_team":"team"})
    team_map = pd.concat([t1,t2]).drop_duplicates().set_index("team_id")["team"].to_dict()

    # Player -> team mapping
    pt = l[["player_id","team_id"]].drop_duplicates(subset="player_id", keep="last")
    pt["team"] = pt["team_id"].map(team_map)

    # Override positions with real-world data where available
    l = l.copy()
    l["position"] = l.apply(
        lambda x: REAL_POSITIONS.get(x["player_name"], x["position"]), axis=1
    )

    # Match stage rank
    m = m.copy()
    m["stage_rank"] = m["stage"].map(STAGE_RANK)
    # Per-team max stage
    team_stage = pd.concat([
        m[["home_team_id","stage_rank"]].rename(columns={"home_team_id":"team_id"}),
        m[["away_team_id","stage_rank"]].rename(columns={"away_team_id":"team_id"})
    ]).groupby("team_id")["stage_rank"].max()

    return m, g, r, l, md, pt, team_map, team_stage


def estimate_age_2026(player_name):
    """Estimate player age in 2026 based on known birth year or heuristics.
    The builder assigns birth_year = year - random.randint(18, 36), so ages 18-36.
    """
    if not isinstance(player_name, str):
        return 27
    # Check known birth years first
    for name_key, by in BIRTH_YEARS.items():
        if name_key.lower() in player_name.lower() or player_name.lower() in name_key.lower():
            age = 2026 - by
            if 18 <= age <= 40:
                return age
    # For generic names (e.g., "Canada_3"), deterministic age spread
    if "_" in player_name and player_name.split("_")[0].isalpha():
        h = hash(player_name) % 19  # 0-18
        return 18 + h  # 18-36
    return 27


def predict_golden_boot(g, r, l, m, pt, team_map, team_stage):
    """Golden Boot: top scorer probability distribution.
    Uses actual goals + tiebreaker metrics + Poisson variance.
    """
    gs = g.groupby(["player_id","player_name"]).size().reset_index(name="goals")
    gs["team"] = gs["player_id"].map(pt.set_index("player_id")["team"])
    gs = gs.sort_values("goals", ascending=False).reset_index(drop=True)

    max_goals = gs["goals"].max()
    # Only players tied for the lead (max goals)
    contenders = gs[gs["goals"] == max_goals].copy()
    # If too few, expand to include max-1
    if len(contenders) < 3:
        contenders = gs[gs["goals"] >= max(max_goals - 1, 1)].copy()

    if len(contenders) == 0:
        contenders = gs.head(1).copy()

    # Add tiebreaker features: assists, minutes, stage reached
    r_agg = r.groupby("player_id").agg(
        total_mins=("minutes_played","sum"),
        total_assists=("assists","sum")
    ).reset_index()
    contenders = contenders.merge(r_agg, on="player_id", how="left")

    # Add stage rank
    pt2 = pt[["player_id","team_id"]].drop_duplicates(subset="player_id", keep="last")
    contenders = contenders.merge(pt2, on="player_id", how="left")
    contenders["stage_rank"] = contenders["team_id"].map(team_stage).fillna(0)

    # Composite score = Poisson expectation + tiebreakers
    scores = []
    for _, row in contenders.iterrows():
        lam = max(row["goals"], 0.5)
        p_at_least = 1.0 - sum(math.exp(-lam) * (lam**k) / math.factorial(k) for k in range(0, max_goals))
        p_at_least = max(p_at_least, 0.01)
        tb = row.get("total_assists", 0) * 0.02 + np.log1p(row.get("total_mins", 90)) * 0.005 + row.get("stage_rank", 0) * 0.01
        scores.append(p_at_least + tb)

    contenders = contenders.copy()
    contenders["score"] = scores
    contenders = contenders.sort_values("score", ascending=False).reset_index(drop=True)

    raw = np.array(contenders["score"])
    prob = raw / raw.sum()

    contenders["prob"] = prob
    contenders["prob_ci_low"] = np.maximum(0, prob - 0.03)
    contenders["prob_ci_high"] = np.minimum(1, prob + 0.03)

    return contenders.to_dict("records"), max_goals


def predict_golden_ball(r, l, m, pt, team_map, team_stage):
    """Golden Ball: best player probability based on rating, stage, position, minutes.
    Composite score = avg_rating × stage_weight × sqrt(min/270).
    """
    # Player aggregate ratings
    agg = r.groupby("player_id").agg(
        avg_rating=("rating","mean"),
        mins=("minutes_played","sum"),
        goals=("goals","sum"),
        assists=("assists","sum"),
        matches=("match_id","nunique")
    ).reset_index()

    # Merge player info
    agg = agg.merge(pt[["player_id","team_id","team"]], on="player_id", how="left")
    agg["name"] = agg["player_id"].map(
        l[["player_id","player_name"]].drop_duplicates().set_index("player_id")["player_name"]
    )
    agg["position"] = agg["player_id"].map(
        l[["player_id","position"]].drop_duplicates(subset="player_id", keep="last").set_index("player_id")["position"]
    )

    # Filter: at least 270 min (3 full matches)
    agg = agg[agg["mins"] >= 270].copy()

    # Stage weight: use max stage for player's team
    agg["stage_rank"] = agg["team_id"].map(team_stage).fillna(0).astype(int)
    stage_names = list(STAGE_RANK.keys())
    agg["stage_name"] = agg["stage_rank"].apply(lambda x: stage_names[x] if x < len(stage_names) else "Group Stage")
    agg["stage_weight"] = agg["stage_name"].map(STAGE_WEIGHT).fillna(0.6)

    # Composite score
    agg["score"] = agg["avg_rating"] * agg["stage_weight"] * np.sqrt(agg["mins"] / 270.0)
    # Add small bonuses
    agg["score"] += agg["goals"] * 0.05 + agg["assists"] * 0.03

    # Softmax to probabilities (top 20 contenders)
    contenders = agg.sort_values("score", ascending=False).head(20).copy()
    # Temperature softmax
    scores = contenders["score"].values
    scores = scores - scores.max()  # numerical stability
    exp_s = np.exp(scores * 1.5)  # temperature 0.67
    contenders["prob"] = exp_s / exp_s.sum()

    contenders["prob_ci_low"] = np.maximum(0, contenders["prob"] - 0.03)
    contenders["prob_ci_high"] = np.minimum(1, contenders["prob"] + 0.03)

    return contenders.to_dict("records")


def predict_golden_glove(r, l, m, pt, team_map, team_stage):
    """Golden Glove: best goalkeeper probability.
    Filter to GK position, same method as Golden Ball.
    """
    agg = r.groupby("player_id").agg(
        avg_rating=("rating","mean"),
        mins=("minutes_played","sum"),
        matches=("match_id","nunique")
    ).reset_index()

    agg = agg.merge(pt[["player_id","team_id","team"]], on="player_id", how="left")
    agg["name"] = agg["player_id"].map(
        l[["player_id","player_name"]].drop_duplicates().set_index("player_id")["player_name"]
    )
    # Filter to GK
    gk_ids = l[l["position"]=="GK"]["player_id"].unique()
    agg = agg[agg["player_id"].isin(gk_ids)].copy()
    agg = agg[agg["mins"] >= 270].copy()

    agg["stage_rank"] = agg["team_id"].map(team_stage).fillna(0).astype(int)
    stage_names = list(STAGE_RANK.keys())
    agg["stage_name"] = agg["stage_rank"].apply(lambda x: stage_names[x] if x < len(stage_names) else "Group Stage")
    agg["stage_weight"] = agg["stage_name"].map(STAGE_WEIGHT).fillna(0.6)

    agg["score"] = agg["avg_rating"] * agg["stage_weight"] * np.sqrt(agg["mins"] / 270.0)

    contenders = agg.sort_values("score", ascending=False).head(10).copy()
    scores = contenders["score"].values
    scores = scores - scores.max()
    exp_s = np.exp(scores * 1.5)
    contenders["prob"] = exp_s / exp_s.sum()

    contenders["prob_ci_low"] = np.maximum(0, contenders["prob"] - 0.03)
    contenders["prob_ci_high"] = np.minimum(1, contenders["prob"] + 0.03)

    return contenders.to_dict("records")


def predict_best_young_player(r, l, m, pt, team_map, team_stage):
    """Best Young Player: highest-rated player aged 21 or under.
    Estimate ages from known birth years, or from position-based heuristics.
    """
    agg = r.groupby("player_id").agg(
        avg_rating=("rating","mean"),
        mins=("minutes_played","sum"),
        goals=("goals","sum"),
        assists=("assists","sum"),
        matches=("match_id","nunique")
    ).reset_index()

    agg = agg.merge(pt[["player_id","team_id","team"]], on="player_id", how="left")
    agg["name"] = agg["player_id"].map(
        l[["player_id","player_name"]].drop_duplicates().set_index("player_id")["player_name"]
    )
    agg["position"] = agg["player_id"].map(
        l[["player_id","position"]].drop_duplicates(subset="player_id", keep="last").set_index("player_id")["position"]
    )

    # Estimate age
    agg["age_2026"] = agg["name"].apply(estimate_age_2026)

    # Filter to under-23 (U21 is strict, but in synthetic data allow U23 for meaningful candidates)
    agg = agg[agg["age_2026"] <= 23].copy()
    agg = agg[agg["mins"] >= 180].copy()

    if len(agg) == 0:
        # Fallback: youngest players with any minutes
        agg = r.groupby("player_id").agg(
            avg_rating=("rating","mean"), mins=("minutes_played","sum")
        ).reset_index()
        agg = agg.merge(pt[["player_id","team_id","team"]], on="player_id", how="left")
        agg["name"] = agg["player_id"].map(
            l[["player_id","player_name"]].drop_duplicates().set_index("player_id")["player_name"]
        )
        agg["age_2026"] = agg["name"].apply(estimate_age_2026)
        agg = agg[agg["age_2026"] <= 25].copy()
        agg = agg[agg["mins"] >= 90].copy()

    agg["stage_rank"] = agg["team_id"].map(team_stage).fillna(0).astype(int)
    stage_names = list(STAGE_RANK.keys())
    agg["stage_name"] = agg["stage_rank"].apply(lambda x: stage_names[x] if x < len(stage_names) else "Group Stage")
    agg["stage_weight"] = agg["stage_name"].map(STAGE_WEIGHT).fillna(0.6)

    # Youth bonus: younger players get a boost
    agg["youth_bonus"] = np.maximum(0, 1.2 - agg["age_2026"] * 0.05)
    agg["score"] = (agg["avg_rating"] * agg["stage_weight"] * np.sqrt(agg["mins"] / 180.0)
                    * agg["youth_bonus"]
                    + agg.get("goals", 0) * 0.05 + agg.get("assists", 0) * 0.03)

    contenders = agg.sort_values("score", ascending=False).head(15).copy()
    if len(contenders) == 0:
        return []
    scores = contenders["score"].values
    scores = scores - scores.max()
    exp_s = np.exp(scores * 1.5)
    contenders["prob"] = exp_s / exp_s.sum()
    contenders["prob_ci_low"] = np.maximum(0, contenders["prob"] - 0.03)
    contenders["prob_ci_high"] = np.minimum(1, contenders["prob"] + 0.03)

    return contenders.to_dict("records")


def predict_most_assists(g, r, l, m, pt, team_map, team_stage):
    """Most Assists: probability distribution based on actual assists + tiebreakers."""
    asst = g.dropna(subset=["assist_player_id"]).copy()
    asst["assist_player_id"] = asst["assist_player_id"].astype(int)
    as_agg = asst.groupby(["assist_player_id","assist_name"]).size().reset_index(name="assists")
    as_agg["team"] = as_agg["assist_player_id"].map(pt.set_index("player_id")["team"])
    as_agg = as_agg.sort_values("assists", ascending=False).reset_index(drop=True)

    max_a = as_agg["assists"].max()
    threshold = max(1, max_a - 1)
    contenders = as_agg[as_agg["assists"] >= threshold].copy()

    # Add stage tiebreaker
    pt2 = pt[["player_id","team_id"]].drop_duplicates(subset="player_id", keep="last")
    contenders = contenders.merge(
        pt2.rename(columns={"player_id": "assist_player_id"}),
        on="assist_player_id", how="left"
    )
    contenders["stage_rank"] = contenders["team_id"].map(team_stage).fillna(0)

    if len(contenders) == 0:
        contenders = as_agg.head(1).copy()

    scores = []
    for _, row in contenders.iterrows():
        lam = max(row["assists"], 0.5)
        p_at_least = 1.0 - sum(math.exp(-lam) * (lam**k) / math.factorial(k) for k in range(0, max_a))
        p_at_least = max(p_at_least, 0.01)
        tb = row.get("stage_rank", 0) * 0.02
        scores.append(p_at_least + tb)

    contenders["score"] = scores
    contenders = contenders.sort_values("score", ascending=False).reset_index(drop=True)

    raw = np.array(contenders["score"])
    prob = raw / raw.sum()

    contenders["prob"] = prob
    contenders["prob_ci_low"] = np.maximum(0, prob - 0.03)
    contenders["prob_ci_high"] = np.minimum(1, prob + 0.03)

    return contenders.to_dict("records")


def validate_predictions(predictions):
    """Validate the predictions for correctness."""
    checks = []
    for award_name, entries in predictions.items():
        if not entries:
            checks.append({"award": award_name, "status": "FAIL", "reason": "No entries"})
            continue
        probs = np.array([e["prob"] for e in entries])
        total = probs.sum()
        # Check probability sum close to 1.0
        prob_ok = abs(total - 1.0) < 0.02
        # Check all probs in [0,1]
        range_ok = bool((probs >= 0).all() and (probs <= 1).all())
        # Check CI lower <= prob <= CI upper
        ci_ok = all(
            e.get("prob_ci_low", 0) <= e["prob"] <= e.get("prob_ci_high", 1)
            for e in entries
        )
        # Check sorted descending
        sorted_ok = all(probs[i] >= probs[i+1] for i in range(len(probs)-1))
        # Check no duplicate player_ids
        ids = [e.get("player_id") or e.get("assist_player_id") for e in entries]
        unique_ok = len(ids) == len(set(ids))

        status = "PASS" if all([prob_ok, range_ok, ci_ok, sorted_ok, unique_ok]) else "FAIL"
        checks.append({
            "award": award_name,
            "status": status,
            "n_candidates": len(entries),
            "prob_sum": round(total, 4),
            "prob_ok": prob_ok,
            "range_ok": range_ok,
            "ci_ok": ci_ok,
            "sorted_ok": sorted_ok,
            "unique_ok": unique_ok,
            "top_player": entries[0].get("name") or entries[0].get("player_name") or entries[0].get("assist_name","?"),
            "top_prob": round(entries[0]["prob"], 4),
        })
    return checks


def run():
    """Run all award predictions and generate report."""
    print("Loading 2026 World Cup data...")
    m, g, r, l, md, pt, team_map, team_stage = load_data()
    print(f"  {len(m)} matches, {len(g)} goals, {len(r)} ratings, {len(l)} lineups")

    print("\n=== GOLDEN BOOT (Top Scorer) ===")
    gb, max_g = predict_golden_boot(g, r, l, m, pt, team_map, team_stage)
    for e in gb[:5]:
        print(f"  {e['player_name']:20s} ({e['team']:15s}) {int(e['goals'])}g  P={e['prob']:.1%}")

    print("\n=== GOLDEN BALL (Best Player) ===")
    gb2 = predict_golden_ball(r, l, m, pt, team_map, team_stage)
    for e in gb2[:5]:
        print(f"  {e['name']:20s} ({e['team']:15s}) {e['position']:4s} score={e['score']:.2f}  P={e['prob']:.1%}")

    print("\n=== GOLDEN GLOVE (Best GK) ===")
    gg = predict_golden_glove(r, l, m, pt, team_map, team_stage)
    for e in gg[:5]:
        print(f"  {e['name']:20s} ({e['team']:15s}) score={e['score']:.2f}  P={e['prob']:.1%}")

    print("\n=== BEST YOUNG PLAYER ===")
    byp = predict_best_young_player(r, l, m, pt, team_map, team_stage)
    for e in byp[:5]:
        print(f"  {e['name']:20s} ({e['team']:15s}) age={int(e.get('age_2026',0))} score={e['score']:.2f}  P={e['prob']:.1%}")

    print("\n=== MOST ASSISTS ===")
    ma = predict_most_assists(g, r, l, m, pt, team_map, team_stage)
    for e in ma[:5]:
        print(f"  {e['assist_name']:20s} ({e['team']:15s}) {int(e['assists'])}a  P={e['prob']:.1%}")

    # Build report
    predictions = {
        "golden_boot": gb,
        "golden_ball": gb2,
        "golden_glove": gg,
        "best_young_player": byp,
        "most_assists": ma,
    }

    # Validation
    print("\n=== VALIDATION ===")
    checks = validate_predictions(predictions)
    all_pass = all(c["status"] == "PASS" for c in checks)
    for c in checks:
        icon = "PASS" if c["status"] == "PASS" else "FAIL"
        print(f"  [{icon}] {c['award']}: {c['n_candidates']} candidates, prob_sum={c['prob_sum']}, "
              f"top={c['top_player']} ({c['top_prob']:.1%})")

    # Save report
    report = {
        "tournament": "2026 FIFA World Cup",
        "champion": m[m["stage"]=="Final"].iloc[0]["home_team"] if m[m["stage"]=="Final"].iloc[0]["home_score"] > m[m["stage"]=="Final"].iloc[0]["away_score"] else m[m["stage"]=="Final"].iloc[0]["away_team"],
        "predictions": predictions,
        "validation": checks,
        "all_validation_pass": all_pass,
    }

    out_path = BASE / "reports" / "awards_2026.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to {out_path}")
    print(f"All validation checks: {'PASS' if all_pass else 'FAIL'}")

    return report


if __name__ == "__main__":
    run()
