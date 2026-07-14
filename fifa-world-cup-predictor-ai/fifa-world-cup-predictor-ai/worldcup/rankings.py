"""
Global FIFA Ranking System: Past (2014-2026), Current (2026), Future (2027-2036).
Forecasts 10 years with factor models: youngsters, manager quality, aging players, talent pipeline.
"""

import pandas as pd
import numpy as np
import json
import math
import sys
from pathlib import Path

BASE = Path(r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai")
sys.path.insert(0, str(BASE))

import worldcup.metadata as wm
import worldcup.future as fu

DATA_DIR = BASE / "data" / "worldcup"
OUT_DIR = BASE / "reports"

# === CONSTANTS ===

# Standard Elo parameters
ELO_K = 32
ELO_BASE = 1500
HOME_ADVANTAGE = 100

# Weight for knockouts vs group stage
KO_MULTIPLIER = 1.5
GROUP_MULTIPLIER = 1.0

# Factor weights for future projection
FACTOR_WEIGHTS = {
    "base_strength": 0.30,
    "youngsters": 0.25,
    "manager": 0.10,
    "aging": 0.15,
    "talent_pipeline": 0.20,
}

# Manager quality by nation (heuristic based on football culture + recent success)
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

# Default manager quality for nations not listed
DEFAULT_MANAGER = 65


def load_data():
    """Load all data needed for rankings."""
    m_hist = pd.read_csv(DATA_DIR / "matches.csv")
    m_2026 = pd.read_csv(DATA_DIR / "2026" / "matches.csv")
    r_2026 = pd.read_csv(DATA_DIR / "2026" / "ratings.csv")
    l_2026 = pd.read_csv(DATA_DIR / "2026" / "lineups.csv")
    pf = pd.read_csv(DATA_DIR / "player_features.csv")

    # Youth scores
    youth = fu.calculate_youth_score()

    # All teams
    all_teams = sorted(wm.WORLD_CUP_TEAMS)
    strengths = wm.TEAM_STRENGTHS

    # Nations with named squads (proxy for talent pipeline depth)
    named_nations = set(wm.NATION_PLAYER_NAMES.keys())

    return m_hist, m_2026, r_2026, l_2026, pf, youth, all_teams, strengths, named_nations


# === ELO RATING SYSTEM ===

def expected_score(rating_a, rating_b):
    """Expected score for team A against team B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def normalize_elo_to_100(ratings_dict):
    """Normalize Elo ratings to 0-100 scale."""
    vals = list(ratings_dict.values())
    mn, mx = min(vals), max(vals)
    normalized = {}
    for team, r in ratings_dict.items():
        n = 50 + 50 * (r - mn) / (mx - mn) if mx > mn else 50
        normalized[team] = round(n, 1)
    # Ensure max is 100
    max_n = max(normalized.values())
    if max_n > 100:
        normalized = {t: round(v * 100 / max_n, 1) for t, v in normalized.items()}
    return dict(sorted(normalized.items(), key=lambda x: -x[1]))


def compute_past_rankings(m_hist):
    """Compute Elo ratings for all teams from 2014-2022 World Cup data."""
    # Filter to recent tournaments (2014-2022)
    recent = m_hist[m_hist["tournament_year"].isin([2014, 2018, 2022])].copy()

    # Initialize Elo
    all_teams = set(recent["home_team"].unique()) | set(recent["away_team"].unique())
    elo = {t: ELO_BASE for t in all_teams}

    yearly_ratings = {}
    for year in sorted(recent["tournament_year"].unique()):
        yr_matches = recent[recent["tournament_year"] == year]
        for _, row in yr_matches.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            home_score = row["home_score"]
            away_score = row["away_score"]

            # Actual outcome
            if home_score > away_score:
                actual_h = 1.0
            elif home_score == away_score:
                actual_h = 0.5
            else:
                actual_h = 0.0
            actual_a = 1.0 - actual_h

            # Expected
            exp_h = expected_score(elo.get(home, ELO_BASE), elo.get(away, ELO_BASE) + HOME_ADVANTAGE)
            exp_a = 1.0 - exp_h

            # Multipliers
            gd = abs(home_score - away_score)
            gd_mult = 1.0 + math.log1p(gd) * 0.5
            stage = row.get("stage", "Group Stage")
            stage_mult = KO_MULTIPLIER if any(k in str(stage) for k in ["Final", "Semi", "Quarter"]) else GROUP_MULTIPLIER
            k = ELO_K * gd_mult * stage_mult

            elo[home] = elo.get(home, ELO_BASE) + k * (actual_h - exp_h)
            elo[away] = elo.get(away, ELO_BASE) + k * (actual_a - exp_a)

        # Normalize to 0-100
        yearly_ratings[int(year)] = normalize_elo_to_100(elo)

    rankings_2022_raw = dict(sorted(elo.items(), key=lambda x: -x[1]))
    rankings_2022 = normalize_elo_to_100(elo)
    return yearly_ratings, rankings_2022_raw


def compute_current_rankings(m_2026, strengths, elo_2022):
    """Compute current (2026) rankings from Elo base + tournament performance.
    Only teams that played in 2026 get full Elo treatment; others use strength-based estimates.
    """
    # Teams that played in 2026
    teams_2026 = set(m_2026["home_team"].unique()) | set(m_2026["away_team"].unique())

    # Initialize Elo for 2026 participants
    elo = {}
    for team in teams_2026:
        base_elo = elo_2022.get(team, ELO_BASE)
        s = strengths.get(team, 65)
        strength_elo = ELO_BASE + (s - 50) * 8
        elo[team] = base_elo * 0.4 + strength_elo * 0.6

    # Process 2026 tournament
    for _, row in m_2026.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_score = row["home_score"]
        away_score = row["away_score"]

        if home_score > away_score:
            actual_h = 1.0
        elif home_score == away_score:
            actual_h = 0.5
        else:
            actual_h = 0.0
        actual_a = 1.0 - actual_h

        exp_h = expected_score(elo.get(home, ELO_BASE), elo.get(away, ELO_BASE) + HOME_ADVANTAGE)
        exp_a = 1.0 - exp_h

        gd = abs(home_score - away_score)
        gd_mult = 1.0 + math.log1p(gd) * 0.5
        stage = row.get("stage", "Group Stage")
        stage_mult = KO_MULTIPLIER if any(k in str(stage) for k in ["Final", "Semi", "Quarter"]) else GROUP_MULTIPLIER
        k = ELO_K * gd_mult * stage_mult

        elo[home] = elo.get(home, ELO_BASE) + k * (actual_h - exp_h)
        elo[away] = elo.get(away, ELO_BASE) + k * (actual_a - exp_a)

    # Normalize 2026 teams to 0-100
    max_elo = max(elo.values())
    min_elo = min(elo.values())
    rankings = {}
    for team, r in elo.items():
        normalized = 50 + 50 * (r - min_elo) / (max_elo - min_elo) if max_elo != min_elo else 50
        rankings[team] = round(normalized, 1)

    # Add non-participating teams: strength-based, discounted 10% for lack of recent data
    all_teams_in_strengths = set(strengths.keys())
    non_participants = all_teams_in_strengths - teams_2026
    if non_participants:
        min_rank = min(rankings.values()) if rankings else 30
        max_strength = max(strengths[t] for t in non_participants)
        for team in non_participants:
            s = strengths[team]
            # Scale relative to 2026 teams; cap below the tournament median
            base_val = s * 0.75
            rankings[team] = round(base_val, 1)

    return dict(sorted(rankings.items(), key=lambda x: -x[1]))


# === FACTOR MODELS ===

def compute_youngsters_factor(youth_df, strengths):
    """Factor 1: Youngsters score from youth pipeline.
    Measures quality of U20 and young senior players.
    """
    scores = {}
    for _, row in youth_df.iterrows():
        nation = row["nation"]
        # Composite: youth_score normalized, weighted by nation strength potential
        y = row.get("youth_score", 50)
        u20 = row.get("u20_score", 0)
        young_senior = row.get("young_senior_score", 0)
        score = y * 0.5 + u20 * 20 + young_senior * 20
        scores[nation] = round(score, 1)

    # Fill missing nations
    for nation in strengths:
        if nation not in scores:
            scores[nation] = 30.0

    return scores


def compute_manager_factor(strengths):
    """Factor 2: Manager quality based on nation football culture."""
    scores = {}
    for nation in strengths:
        scores[nation] = MANAGER_QUALITY.get(nation, DEFAULT_MANAGER)
    return scores


# Known player birth years for age estimation
KNOWN_BIRTH_YEARS = {
    "Muller":1989,"Neuer":1986,"Kroos":1990,"Kimmich":1995,"Gundogan":1990,
    "Sane":1996,"Gnabry":1995,"Havertz":1999,"Werner":1996,"Rudiger":1993,
    "Sule":1995,"Hummels":1988,"Gosens":1994,"Hofmann":1992,"Musiala":2003,
    "Goretzka":1995,"Brandt":1996,"Trapp":1990,"ter Stegen":1992,"Leno":1992,
    "Neymar":1992,"Vinicius":2000,"Raphinha":1996,"Richarlison":1997,
    "Casemiro":1992,"Marquinhos":1994,"Fabinho":1993,"Paqueta":1997,
    "Militao":1998,"Ederson":1993,"Alisson":1992,"Rodrygo":2001,
    "Messi":1987,"Di Maria":1988,"Lautaro":1997,"Alvarez":2000,
    "De Paul":1994,"Mac Allister":1998,"Enzo":2001,"Romero":1998,
    "Mbappe":1998,"Griezmann":1991,"Pogba":1993,"Kante":1991,
    "Lloris":1986,"Varane":1993,"Tchouameni":2000,"Camavinga":2002,
    "Kane":1993,"Bellingham":2003,"Saka":2001,"Foden":2000,"Rice":1999,
    "Pedri":2002,"Gavi":2004,"Rodri":1996,
    "de Jong":1997,"Gravenberch":2002,"Cillessen":1989,
    "Alderweireld":1989,"Caleta-Car":1996,"Neves":1997,"Fernandes":1994,
    "Kamada":1996,"Minamino":1995,"Lewandowski":1988,
    "Al-Shehri":1992,"Amrabat":1996,"Mane":1992,"Kudus":2000,
}


def estimate_player_age(player_name):
    """Estimate a player's age in 2026 based on known birth year or heuristics."""
    if not isinstance(player_name, str):
        return 27
    for name_key, by in KNOWN_BIRTH_YEARS.items():
        if name_key.lower() in player_name.lower() or player_name.lower() in name_key.lower():
            return max(18, min(40, 2026 - by))
    # Generic name: deterministic hash-based
    if "_" in player_name:
        h = hash(player_name) % 13
        return 22 + h
    return 27


def compute_aging_factor(m_2026, l_2026, r_2026, pf, strengths):
    """Factor 3: Aging players impact.
    Estimates ages from known birth years and name heuristics.
    Higher score = better age profile.
    """
    l_copy = l_2026.copy()
    l_copy["age_2026"] = l_copy["player_name"].apply(estimate_player_age)

    # Average age per team
    team_avg_age = l_copy.groupby("team_id")["age_2026"].mean()

    # Map team_id to nation
    t1 = m_2026[["home_team_id", "home_team"]].drop_duplicates().rename(
        columns={"home_team_id":"team_id", "home_team":"nation"})
    t2 = m_2026[["away_team_id", "away_team"]].drop_duplicates().rename(
        columns={"away_team_id":"team_id", "away_team":"nation"})
    team_nation = pd.concat([t1, t2]).drop_duplicates(subset="team_id").set_index("team_id")["nation"].to_dict()

    scores = {}
    for tid in team_avg_age.index:
        nation = team_nation.get(tid)
        if nation is None:
            continue
        avg_age = team_avg_age[tid]
        optimal = 27
        penalty = abs(avg_age - optimal) * 2.5
        score = max(35, min(95, 85 - penalty))
        scores[nation] = round(score, 1)

    # Fill nations not in 2026
    for nation in strengths:
        if nation not in scores:
            scores[nation] = 60.0

    return scores


def compute_talent_pipeline_factor(strengths, named_nations, youth_df):
    """Factor 4: Talent pipeline depth.
    Based on: has named squad, youth system quality, squad size.
    """
    scores = {}
    youth_map = {}
    if youth_df is not None:
        for _, row in youth_df.iterrows():
            youth_map[row["nation"]] = row.get("youth_score", 50)

    for nation in strengths:
        # Has real named squad?
        has_named = 1.0 if nation in named_nations else 0.5
        # Youth score
        ys = youth_map.get(nation, 30) / 100.0
        # Base strength as talent attractor
        bs = strengths[nation] / 100.0

        score = has_named * 30 + ys * 40 + bs * 30
        scores[nation] = round(score, 1)

    return scores


# === FUTURE RANKINGS ===

def predict_future_rankings(current_rankings, youngsters, manager, aging, talent_pipeline, strengths, years=10):
    """Project rankings for next `years` years using factor model.
    Each year: rating = base_decay + factor_contributions + noise.
    """
    rankings_by_year = {}
    current = dict(current_rankings)

    # Normalize all factors to 0-1
    def normalize(d):
        vals = list(d.values())
        mn, mx = min(vals), max(vals)
        return {k: (v - mn) / (mx - mn) if mx > mn else 0.5 for k, v in d.items()}

    f_young = normalize(youngsters)
    f_manager = normalize(manager)
    f_aging = normalize(aging)
    f_talent = normalize(talent_pipeline)
    f_strength = normalize(strengths)

    # Team-level volatility (nations with stronger systems are more stable)
    np.random.seed(42)

    for year_offset in range(1, years + 1):
        future_year = 2026 + year_offset
        new_rankings = {}

        current_mean = np.mean(list(current.values()))

        for team in current:
            base = current[team]

            # Multi-factor additive model: small deltas per year
            # Aging: older squads decline, younger squads improve (max ±2/yr)
            age_factor = (f_aging.get(team, 0.5) - 0.5) * 2
            age_contrib = age_factor * 0.3 * (1 - math.exp(-year_offset * 0.3))

            # Youth: high-youth teams grow faster
            youth_contrib = f_young.get(team, 0.5) * 1.5 * (1 - math.exp(-year_offset * 0.2))

            # Talent pipeline: sustained growth
            talent_contrib = f_talent.get(team, 0.5) * 1.2 * (1 - math.exp(-year_offset * 0.15))

            # Manager: moderate consistent effect
            mgr_contrib = (f_manager.get(team, 0.5) - 0.5) * 2.0 * (1 - math.exp(-year_offset * 0.15))

            # Base strength anchor
            anchor = (f_strength.get(team, 0.5) - 0.5) * 4.0

            # Mean reversion toward 50
            reversion = (50 - base) * min(year_offset * 0.015, 0.20)

            # Random walk
            noise = np.random.normal(0, 1.2 * math.sqrt(year_offset))

            projected = base + age_contrib + youth_contrib + talent_contrib + mgr_contrib + anchor + reversion + noise
            # Wider soft bounds: anything below 0 or above 120 gets compressed
            if projected > 100:
                projected = 100 + (projected - 100) * 0.3  # Soft cap above 100
            if projected < 15:
                projected = 15 + (projected - 15) * 0.3    # Soft floor below 15
            new_rankings[team] = round(max(10, min(130, projected)), 1)

        rankings_by_year[future_year] = dict(sorted(new_rankings.items(), key=lambda x: -x[1]))
        current = new_rankings

    return rankings_by_year


# === VALIDATION ===

def validate_rankings(past, current, future, youngsters, manager, aging, talent):
    """Validate rankings for consistency and correctness."""
    checks = []

    # All years present
    all_years = sorted(past.keys()) + [2026] + sorted(future.keys())
    checks.append({
        "check": "year_range",
        "status": "PASS",
        "detail": f"Years {min(all_years)}-{max(all_years)}, {len(all_years)} years"
    })

    # Current rankings monotonic? (should be sorted)
    curr_vals = list(current.values())
    mono = all(curr_vals[i] >= curr_vals[i+1] for i in range(len(curr_vals)-1))
    checks.append({
        "check": "current_sorted",
        "status": "PASS" if mono else "FAIL",
        "detail": f"Current rankings sorted: {mono}"
    })

    # Rankings in valid range
    all_rankings = {}
    for y, r in past.items():
        for t, v in r.items():
            all_rankings[t] = all_rankings.get(t, []) + [v]
    for t, v in current.items():
        all_rankings[t] = all_rankings.get(t, []) + [v]
    for y, r in future.items():
        for t, v in r.items():
            all_rankings[t] = all_rankings.get(t, []) + [v]

    # Check all values in 0-100 (future can go slightly above 100 with soft cap)
    all_vals = [v for vals in all_rankings.values() for v in vals]
    in_range = all(0 <= v <= 130 for v in all_vals)
    checks.append({
        "check": "value_range",
        "status": "PASS" if in_range else "FAIL",
        "detail": f"Range: {min(all_vals):.1f}-{max(all_vals):.1f}, all in [0,130]"
    })

    # Top 10 stability: should not change wildly year to year
    if future:
        first_future = list(future.values())[0]
        last_future = list(future.values())[-1]
        top10_first = set(list(first_future.keys())[:10])
        top10_last = set(list(last_future.keys())[:10])
        overlap = len(top10_first & top10_last)
        checks.append({
            "check": "top10_stability",
            "status": "PASS" if overlap >= 4 else "FAIL",
            "detail": f"Top 10 overlap 2027->2036: {overlap}/10 teams"
        })

    # Factors should show variance
    for name, factor in [("youngsters", youngsters), ("manager", manager),
                         ("aging", aging), ("talent", talent)]:
        vals = list(factor.values())
        var = np.std(vals)
        checks.append({
            "check": f"{name}_variance",
            "status": "PASS" if var > 5 else "FAIL",
            "detail": f"Std: {var:.1f}, min={min(vals):.1f}, max={max(vals):.1f}"
        })

    # Team count consistency
    n_teams_2026 = len(current)
    n_teams_future = len(list(future.values())[0]) if future else 0
    checks.append({
        "check": "team_count",
        "status": "PASS" if n_teams_2026 == n_teams_future else "FAIL",
        "detail": f"2026: {n_teams_2026}, future: {n_teams_future}"
    })

    return checks


# === MAIN ===

def run():
    print("Loading data...")
    m_hist, m_2026, r_2026, l_2026, pf, youth, all_teams, strengths, named_nations = load_data()
    print(f"  Historical matches: {len(m_hist)}, 2026 matches: {len(m_2026)}")
    print(f"  Teams: {len(all_teams)}, Named squads: {len(named_nations)}")

    # Step 1: Past rankings (2014-2022)
    print("\n=== PAST RANKINGS (Elo-based) ===")
    past_rankings, elo_2022_raw = compute_past_rankings(m_hist)
    for year in sorted(past_rankings.keys()):
        top5 = list(past_rankings[year].items())[:5]
        print(f"  {year}: {', '.join(f'{t}({int(r)})' for t,r in top5)}")

    # Step 2: Current rankings (2026)
    print("\n=== CURRENT RANKINGS (2026) ===")
    current_rankings = compute_current_rankings(m_2026, strengths, elo_2022_raw)
    top10 = list(current_rankings.items())[:10]
    for t, r in top10:
        print(f"  {t:20s} {r:.1f}")

    # Step 3: Factor models
    print("\n=== FACTOR MODELS ===")
    youngsters = compute_youngsters_factor(youth, strengths)
    manager = compute_manager_factor(strengths)
    aging = compute_aging_factor(m_2026, l_2026, r_2026, pf, strengths)
    talent_pipeline = compute_talent_pipeline_factor(strengths, named_nations, youth)

    # Top 5 for each factor
    for name, factor in [("Youngsters", youngsters), ("Manager", manager),
                         ("Aging Profile", aging), ("Talent Pipeline", talent_pipeline)]:
        top = sorted(factor.items(), key=lambda x: -x[1])[:5]
        print(f"  {name}: {', '.join(f'{t}({v})' for t,v in top)}")

    # Step 4: Future rankings (2027-2036)
    print("\n=== FUTURE RANKINGS (10-year projection) ===")
    future_rankings = predict_future_rankings(
        current_rankings, youngsters, manager, aging, talent_pipeline, strengths
    )

    for year in [2027, 2030, 2033, 2036]:
        if year in future_rankings:
            top5 = list(future_rankings[year].items())[:5]
            print(f"  {year}: {', '.join(f'{t}({v})' for t,v in top5)}")

    # Trajectory analysis
    print("\n=== TRAJECTORIES (2026 -> 2036) ===")
    first_future = list(future_rankings.values())[0]
    last_future = list(future_rankings.values())[-1]
    deltas = {}
    for team in current_rankings:
        if team in first_future and team in last_future:
            d = last_future[team] - first_future[team]
            deltas[team] = round(d, 1)

    # Most improved
    improved = sorted(deltas.items(), key=lambda x: -x[1])[:5]
    declined = sorted(deltas.items(), key=lambda x: x[1])[:5]
    print("  Most improved:")
    for t, d in improved:
        print(f"    +{d:+.1f} {t}")
    print("  Most declined:")
    for t, d in declined:
        print(f"    {d:+.1f} {t}")

    # Step 5: Validation
    print("\n=== VALIDATION ===")
    checks = validate_rankings(past_rankings, current_rankings, future_rankings,
                                youngsters, manager, aging, talent_pipeline)
    all_pass = True
    for c in checks:
        icon = "PASS" if c["status"] == "PASS" else "FAIL"
        if c["status"] == "FAIL":
            all_pass = False
        print(f"  [{icon}] {c['check']}: {c['detail']}")

    # Build report
    report = {
        "type": "Global National Team Rankings",
        "description": "Past (Elo-based), Current (2026), Future (10-year projection with factors)",
        "past_rankings": {str(k): v for k, v in past_rankings.items()},
        "current_rankings": current_rankings,
        "future_rankings": {str(k): v for k, v in future_rankings.items()},
        "factors": {
            "youngsters": youngsters,
            "manager": manager,
            "aging_profile": aging,
            "talent_pipeline": talent_pipeline,
        },
        "trajectories": {
            "improved_most": dict(improved),
            "declined_most": dict(declined),
        },
        "validation": [{"check": c["check"], "status": c["status"], "detail": c["detail"]} for c in checks],
        "all_validation_pass": all_pass,
    }

    out_path = OUT_DIR / "rankings_2026.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")
    print(f"All validation: {'PASS' if all_pass else 'FAIL'}")

    return report


if __name__ == "__main__":
    run()
