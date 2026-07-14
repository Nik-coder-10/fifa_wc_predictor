"""
Football Future Index (FFI): Composite index ranking nations across 6 dimensions.
Dimensions: Talent Pipeline, Manager Quality, Financial Strength, League Development,
            Average Squad Age (inverted), Youth Production.
"""

import pandas as pd
import numpy as np
import json, math, sys
from pathlib import Path

BASE = Path(r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai")
sys.path.insert(0, str(BASE))
import worldcup.metadata as wm
import worldcup.future as fu

DATA_DIR = BASE / "data" / "worldcup"

# Manager quality (reused from rankings.py)
MANAGER_QUALITY = {
    "Argentina": 88, "Brazil": 90, "France": 92, "Germany": 91,
    "Italy": 87, "Spain": 88, "England": 85, "Netherlands": 86,
    "Portugal": 84, "Belgium": 83, "Croatia": 80, "Uruguay": 78,
    "Colombia": 77, "Denmark": 79, "Switzerland": 77, "USA": 75,
    "Mexico": 76, "Japan": 78, "South Korea": 76, "Senegal": 74,
    "Morocco": 75, "Nigeria": 73, "Ghana": 72, "Egypt": 73,
    "Algeria": 72, "Cameroon": 71, "Ivory Coast": 72, "Tunisia": 71,
    "Russia": 73, "Sweden": 76, "Poland": 75, "Serbia": 74,
    "Austria": 73, "Czech Republic": 74, "Turkey": 73, "Ukraine": 72,
    "Wales": 72, "Scotland": 71, "Norway": 73, "Hungary": 72,
    "Saudi Arabia": 68, "Iran": 69, "Australia": 72, "Canada": 71,
    "Costa Rica": 69, "Panama": 65, "Paraguay": 70, "Peru": 71,
    "Chile": 76, "Ecuador": 72, "Venezuela": 68, "Bolivia": 64,
    "South Africa": 68, "Mali": 65, "Burkina Faso": 64, "DR Congo": 65,
    "Zambia": 63, "Guinea": 62, "Cape Verde": 63, "Equatorial Guinea": 60,
    "Comoros": 58, "Madagascar": 61, "Mauritania": 58, "Namibia": 59,
    "Sudan": 57, "Togo": 60, "Zimbabwe": 61, "Eswatini": 55,
    "Lesotho": 54, "Djibouti": 52, "Somalia": 51, "South Sudan": 53,
    "New Zealand": 60, "Fiji": 52,
}
DEFAULT_MANAGER = 65

# League development: composite of football culture, league quality, infrastructure
LEAGUE_STRENGTH = {
    "England": 95, "Spain": 93, "Germany": 92, "Italy": 90, "France": 88,
    "Brazil": 82, "Portugal": 80, "Netherlands": 78, "Argentina": 77,
    "Belgium": 74, "Turkey": 72, "Russia": 71, "USA": 70, "Mexico": 70,
    "Japan": 69, "Scotland": 68, "Netherlands": 78,
}
# Default league strength based on football culture regions
REGION_LEAGUE = {
    "Western Europe": 72, "Southern Europe": 70, "Eastern Europe": 62,
    "South America": 68, "North America": 62, "Africa": 55,
    "Asia": 58, "Oceania": 50,
}


def estimate_league_strength(nation):
    """Estimate domestic league strength for a nation."""
    if nation in LEAGUE_STRENGTH:
        return LEAGUE_STRENGTH[nation]
    # Infer from team strength (football culture)
    s = wm.TEAM_STRENGTHS.get(nation, 60)
    return max(40, min(80, s * 0.7 + 10))


def load_data():
    """Load all data for FFI computation."""
    pf = pd.read_csv(DATA_DIR / "player_features.csv")
    l = pd.read_csv(DATA_DIR / "lineups.csv")
    m = pd.read_csv(DATA_DIR / "matches.csv")
    m2026 = pd.read_csv(DATA_DIR / "2026" / "matches.csv")
    l2026 = pd.read_csv(DATA_DIR / "2026" / "lineups.csv")
    r2026 = pd.read_csv(DATA_DIR / "2026" / "ratings.csv")

    # Youth scores
    youth = fu.calculate_youth_score()

    return pf, l, m, m2026, l2026, r2026, youth


def normalize_minmax(series):
    """Min-max normalize to 0-100."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series([50] * len(series), index=series.index)
    return (series - mn) / (mx - mn) * 100


def compute_talent_pipeline(youth, strengths):
    """Dimension 1: Talent Pipeline quality from youth infrastructure."""
    youth_dict = {}
    if youth is not None:
        for _, row in youth.iterrows():
            youth_dict[row["nation"]] = max(30, row.get("youth_score", 50))

    scores = {}
    for nation in strengths:
        scores[nation] = youth_dict.get(nation, 35.0)
    return scores


def compute_manager_quality(strengths):
    """Dimension 2: Manager quality rating."""
    return {n: float(MANAGER_QUALITY.get(n, DEFAULT_MANAGER)) for n in strengths}


def compute_financial_strength(pf, l, m, strengths):
    """Dimension 3: Financial strength based on market values, squad depth.
    Uses total market value of squad as primary proxy.
    """
    # Historical team mapping
    years = m["tournament_year"].unique()
    pf_l = pf.merge(l[["player_id","team_id"]].drop_duplicates(subset="player_id"), on="player_id", how="inner")

    # Map team_id to nation
    t1 = m[["home_team_id","home_team"]].drop_duplicates().rename(columns={"home_team_id":"team_id","home_team":"nation"})
    t2 = m[["away_team_id","away_team"]].drop_duplicates().rename(columns={"away_team_id":"team_id","away_team":"nation"})
    team_map_all = pd.concat([t1, t2]).drop_duplicates().set_index("team_id")["nation"].to_dict()

    pf_l["nation"] = pf_l["team_id"].map(team_map_all)
    pf_l = pf_l.dropna(subset=["nation"])

    # Total market value by nation (sum of all players)
    total_mv = pf_l.groupby("nation")["market_value_eur"].sum()
    avg_mv = pf_l.groupby("nation")["market_value_eur"].mean()

    # Squad depth (total players)
    squad_depth = pf_l.groupby("nation")["player_id"].nunique()

    scores = {}
    for nation in strengths:
        tm = total_mv.get(nation, 0)
        am = avg_mv.get(nation, 0)
        sd = squad_depth.get(nation, 0)
        # Composite: 50% total market value, 30% avg market value, 20% squad depth
        score = tm * 0.5 + am * 30 * 0.3 + sd * 5000000 * 0.2
        scores[nation] = max(10, score / 1_000_000)

    return scores


def compute_league_development(strengths, named_nations):
    """Dimension 4: League development quality.
    Based on: domestic league strength, named squad (real player infrastructure),
    and football culture.
    """
    named_set = set(named_nations)
    scores = {}
    for nation in strengths:
        ls = estimate_league_strength(nation)
        named_bonus = 20 if nation in named_set else 5
        strength_factor = strengths.get(nation, 60) * 0.3
        score = ls + named_bonus + strength_factor
        scores[nation] = score
    return scores


def compute_squad_age(pf, l, m, strengths):
    """Dimension 5: Average squad age (inverted — younger = higher score).
    Younger squads have more future potential.
    """
    pf_l = pf.merge(l[["player_id","team_id"]].drop_duplicates(subset="player_id"), on="player_id", how="inner")

    t1 = m[["home_team_id","home_team"]].drop_duplicates().rename(columns={"home_team_id":"team_id","home_team":"nation"})
    t2 = m[["away_team_id","away_team"]].drop_duplicates().rename(columns={"away_team_id":"team_id","away_team":"nation"})
    team_map_all = pd.concat([t1, t2]).drop_duplicates().set_index("team_id")["nation"].to_dict()

    pf_l["nation"] = pf_l["team_id"].map(team_map_all)
    pf_l = pf_l.dropna(subset=["nation"])

    avg_age = pf_l.groupby("nation")["age"].mean()

    # Invert: lower age = higher score
    # Score = 100 - (age - min_age) / (max_age - min_age) * 100
    scores = {}
    if len(avg_age) > 0:
        min_a, max_a = avg_age.min(), avg_age.max()
        for nation in strengths:
            a = avg_age.get(nation, 28)
            if max_a > min_a:
                score = 100 - (a - min_a) / (max_a - min_a) * 100
            else:
                score = 50
            scores[nation] = max(5, min(100, score))
    else:
        for nation in strengths:
            scores[nation] = 50.0

    return scores


def compute_youth_production(youth, strengths):
    """Dimension 6: Youth production — quality of U20 players and pipeline depth."""
    youth_dict = {}
    if youth is not None:
        for _, row in youth.iterrows():
            u20 = row.get("u20_score", 0)
            ys = row.get("youth_score", 50)
            young_senior = row.get("young_senior_score", 0)
            # Composite: 40% U20 production, 40% youth system, 20% young senior players
            score = u20 * 35 + ys * 0.3 + young_senior * 30
            youth_dict[row["nation"]] = max(10, score)

    scores = {}
    for nation in strengths:
        scores[nation] = youth_dict.get(nation, 20.0)
    return scores


def compute_ffi(dimensions, weights=None):
    """Combine dimensions into Football Future Index.
    Each dimension is a dict[nation -> score].
    """
    if weights is None:
        weights = {
            "talent_pipeline": 0.20,
            "manager_quality": 0.15,
            "financial_strength": 0.15,
            "league_development": 0.15,
            "squad_age": 0.15,
            "youth_production": 0.20,
        }

    # Get all nations
    all_nations = set()
    for d in dimensions.values():
        all_nations.update(d.keys())

    # Build normalized scores DataFrame
    rows = []
    for nation in sorted(all_nations):
        row = {"nation": nation}
        for dim_name, dim_data in dimensions.items():
            row[dim_name] = dim_data.get(nation, 30)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("nation")

    # Normalize each dimension to 0-100
    for dim in dimensions:
        df[dim] = normalize_minmax(df[dim])

    # Compute composite
    df["ffi"] = sum(df[dim] * weights[dim] for dim in dimensions)

    # Add rankings
    df = df.sort_values("ffi", ascending=False)
    df["rank"] = range(1, len(df) + 1)

    # Dimension ranks
    for dim in dimensions:
        df[f"{dim}_rank"] = df[dim].rank(ascending=False).astype(int)

    return df


def validate_ffi(df, dimensions):
    """Validate FFI results for correctness."""
    checks = []

    # 1. Nation count
    checks.append({
        "check": "nation_count",
        "status": "PASS" if len(df) >= 50 else "FAIL",
        "detail": f"{len(df)} nations ranked"
    })

    # 2. FFI range
    checks.append({
        "check": "ffi_range_0_100",
        "status": "PASS" if 0 <= df["ffi"].min() and df["ffi"].max() <= 100 else "FAIL",
        "detail": f"FFI range: {df['ffi'].min():.1f}-{df['ffi'].max():.1f}"
    })

    # 3. All dimensions normalized 0-100
    for dim in dimensions:
        rng = f"{df[dim].min():.1f}-{df[dim].max():.1f}"
        status = "PASS" if df[dim].min() >= 0 and df[dim].max() <= 100.1 else "FAIL"
        checks.append({
            "check": f"{dim}_range",
            "status": status,
            "detail": f"Range: {rng}"
        })

    # 4. Rankings are monotonic
    checks.append({
        "check": "rank_monotonic",
        "status": "PASS" if all(df["ffi"].iloc[i] >= df["ffi"].iloc[i+1] for i in range(len(df)-1)) else "FAIL",
        "detail": "FFI column sorted descending"
    })

    # 5. Top 10 makes sense (traditional powers)
    top10 = df.head(10).index.tolist()
    traditional = {"Brazil", "Argentina", "France", "Germany", "Spain", "England",
                   "Italy", "Netherlands", "Portugal", "Belgium"}
    overlap = len(set(top10) & traditional)
    checks.append({
        "check": "top10_traditional_powers",
        "status": "PASS" if overlap >= 4 else "FAIL",
        "detail": f"{overlap}/10 traditional powers in top 10: {', '.join(top10)}"
    })

    # 6. All dimensions have variance
    for dim in dimensions:
        std = df[dim].std()
        checks.append({
            "check": f"{dim}_variance",
            "status": "PASS" if std > 10 else "FAIL",
            "detail": f"Std: {std:.1f}"
        })

    # 7. No duplicates in ranks
    checks.append({
        "check": "unique_ranks",
        "status": "PASS" if df["rank"].is_unique else "FAIL",
        "detail": "All rank values unique"
    })

    return checks


def run():
    print("Loading data...")
    pf, l, m, m2026, l2026, r2026, youth = load_data()
    strengths = wm.TEAM_STRENGTHS
    named_nations = list(wm.NATION_PLAYER_NAMES.keys())
    print(f"  {len(strengths)} nations, {len(named_nations)} with named squads")

    print("\n=== COMPUTING 6 DIMENSIONS ===")

    print("  1. Talent Pipeline...")
    talent = compute_talent_pipeline(youth, strengths)

    print("  2. Manager Quality...")
    manager = compute_manager_quality(strengths)

    print("  3. Financial Strength...")
    financial = compute_financial_strength(pf, l, m, strengths)

    print("  4. League Development...")
    league = compute_league_development(strengths, named_nations)

    print("  5. Average Squad Age (inverted)...")
    age = compute_squad_age(pf, l, m, strengths)

    print("  6. Youth Production...")
    youth_prod = compute_youth_production(youth, strengths)

    dimensions = {
        "talent_pipeline": talent,
        "manager_quality": manager,
        "financial_strength": financial,
        "league_development": league,
        "squad_age": age,
        "youth_production": youth_prod,
    }

    print("\n=== FOOTBALL FUTURE INDEX ===")
    weights = {
        "talent_pipeline": 0.20,
        "manager_quality": 0.15,
        "financial_strength": 0.15,
        "league_development": 0.15,
        "squad_age": 0.15,
        "youth_production": 0.20,
    }
    df = compute_ffi(dimensions, weights)

    # Top 20
    print(f"{'Rank':>4} {'Nation':22s} {'FFI':>6s} {'Talent':>7s} {'Mgr':>5s} {'Fin':>5s} {'League':>7s} {'Age':>5s} {'Youth':>6s}")
    print("-" * 75)
    for idx, (nation, row) in enumerate(df.head(20).iterrows(), 1):
        print(f"{idx:>4} {nation:22s} {row['ffi']:>5.1f}  {row['talent_pipeline']:>5.0f}  {row['manager_quality']:>3.0f}  {row['financial_strength']:>3.0f}  {row['league_development']:>5.0f}  {row['squad_age']:>3.0f}  {row['youth_production']:>5.0f}")

    # Best in each dimension
    print("\n=== BEST IN EACH DIMENSION ===")
    for dim in dimensions:
        best = df[dim].idxmax()
        print(f"  {dim:25s}: {best} ({df.loc[best, dim]:.0f})")

    # Bottom 5
    print("\n=== BOTTOM 5 ===")
    for idx, (nation, row) in enumerate(df.tail(5).iterrows(), len(df)-4):
        print(f"  {idx}. {nation:22s} FFI={row['ffi']:.1f}")

    # Validation
    print("\n=== VALIDATION ===")
    checks = validate_ffi(df, list(dimensions.keys()))
    all_pass = all(c["status"] == "PASS" for c in checks)
    for c in checks:
        icon = "PASS" if c["status"] == "PASS" else "FAIL"
        if c["status"] == "FAIL":
            all_pass = False
        print(f"  [{icon}] {c['check']}: {c['detail']}")

    # Save report
    report_data = []
    for nation, row in df.iterrows():
        entry = {"nation": nation, "ffi": round(row["ffi"], 1), "rank": int(row["rank"])}
        for dim in dimensions:
            entry[dim] = round(row[dim], 1)
            entry[f"{dim}_rank"] = int(row[f"{dim}_rank"])
        report_data.append(entry)

    report = {
        "type": "Football Future Index",
        "description": "Composite index across 6 dimensions: Talent Pipeline, Manager Quality, Financial Strength, League Development, Squad Age, Youth Production",
        "weights": weights,
        "rankings": report_data,
        "validation": [{"check": c["check"], "status": c["status"], "detail": c["detail"]} for c in checks],
        "all_validation_pass": all_pass,
    }

    out_path = BASE / "reports" / "ffi_2026.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")
    print(f"All validation: {'PASS' if all_pass else 'FAIL'}")

    return df, report


if __name__ == "__main__":
    run()
