"""
2022 FIFA World Cup Replay & Evaluation.
Simulates every match using the prediction engine, then compares against real results.
"""

import pandas as pd
import numpy as np
import random, json, math, sys
from pathlib import Path
from datetime import datetime, timedelta

BASE = Path(r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai")
sys.path.insert(0, str(BASE))
OUT = BASE / "reports"
DATA = BASE / "data" / "worldcup"

import worldcup.metadata as wm
from worldcup.builder import _generate_match_events, _simulate_penalty_shootout

random.seed(2022)
np.random.seed(2022)

# ── REAL 2022 WORLD CUP STRUCTURE ──

REAL_GROUPS = {
    "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
    "B": ["England", "Iran", "USA", "Wales"],
    "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "Costa Rica", "Germany", "Japan"],
    "F": ["Belgium", "Canada", "Morocco", "Croatia"],
    "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
    "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
}

# REAL 2022 RESULTS for comparison
REAL_RESULTS = {
    # Group A
    ("Qatar", "Ecuador"): (0, 2), ("Senegal", "Netherlands"): (0, 2),
    ("Qatar", "Senegal"): (1, 3), ("Netherlands", "Ecuador"): (1, 1),
    ("Netherlands", "Qatar"): (2, 0), ("Ecuador", "Senegal"): (1, 2),
    # Group B
    ("England", "Iran"): (6, 2), ("USA", "Wales"): (1, 1),
    ("Wales", "Iran"): (0, 2), ("England", "USA"): (0, 0),
    ("Wales", "England"): (0, 3), ("Iran", "USA"): (0, 1),
    # Group C
    ("Argentina", "Saudi Arabia"): (1, 2), ("Mexico", "Poland"): (0, 0),
    ("Poland", "Saudi Arabia"): (2, 0), ("Argentina", "Mexico"): (2, 0),
    ("Poland", "Argentina"): (0, 2), ("Saudi Arabia", "Mexico"): (1, 2),
    # Group D
    ("France", "Australia"): (4, 1), ("Denmark", "Tunisia"): (0, 0),
    ("Tunisia", "Australia"): (0, 1), ("France", "Denmark"): (2, 1),
    ("Australia", "Denmark"): (1, 0), ("Tunisia", "France"): (1, 0),
    # Group E
    ("Spain", "Costa Rica"): (7, 0), ("Germany", "Japan"): (1, 2),
    ("Japan", "Costa Rica"): (0, 1), ("Spain", "Germany"): (1, 1),
    ("Japan", "Spain"): (2, 1), ("Costa Rica", "Germany"): (2, 4),
    # Group F
    ("Belgium", "Canada"): (1, 0), ("Morocco", "Croatia"): (0, 0),
    ("Belgium", "Morocco"): (0, 2), ("Croatia", "Canada"): (4, 1),
    ("Croatia", "Belgium"): (0, 0), ("Canada", "Morocco"): (1, 2),
    # Group G
    ("Switzerland", "Cameroon"): (1, 0), ("Brazil", "Serbia"): (2, 0),
    ("Cameroon", "Serbia"): (3, 3), ("Brazil", "Switzerland"): (1, 0),
    ("Serbia", "Switzerland"): (2, 3), ("Cameroon", "Brazil"): (1, 0),
    # Group H
    ("Uruguay", "South Korea"): (0, 0), ("Portugal", "Ghana"): (3, 2),
    ("South Korea", "Ghana"): (2, 3), ("Portugal", "Uruguay"): (2, 0),
    ("Ghana", "Uruguay"): (0, 2), ("South Korea", "Portugal"): (2, 1),
}

REAL_KO_RESULTS = {
    "Round of 16": [
        ("Netherlands", "USA", 3, 1, False, False),
        ("Argentina", "Australia", 2, 1, False, False),
        ("France", "Poland", 3, 1, False, False),
        ("England", "Senegal", 3, 0, False, False),
        ("Japan", "Croatia", 1, 1, True, True, 1, 3),
        ("Brazil", "South Korea", 4, 1, False, False),
        ("Morocco", "Spain", 0, 0, True, True, 3, 0),
        ("Portugal", "Switzerland", 6, 1, False, False),
    ],
    "Quarter-Final": [
        ("Netherlands", "Argentina", 2, 2, True, True, 3, 4),
        ("France", "England", 2, 1, False, False),
        ("Croatia", "Brazil", 1, 1, True, True, 4, 2),
        ("Morocco", "Portugal", 1, 0, False, False),
    ],
    "Semi-Final": [
        ("Argentina", "Croatia", 3, 0, False, False),
        ("France", "Morocco", 2, 0, False, False),
    ],
    "Third Place": [("Croatia", "Morocco", 2, 1, False, False)],
    "Final": [("Argentina", "France", 3, 3, True, True, 4, 2)],
}

# Player name overrides for 2022 (from metadata)
def get_player_names(nation):
    return wm.NATION_PLAYER_NAMES.get(nation, [f"{nation}_{i}" for i in range(23)])


SQUAD_POSITIONS = ["GK","DEF","DEF","DEF","DEF","MID","MID","MID","MID",
                   "FWD","FWD","FWD","GK","DEF","DEF","MID","MID","FWD",
                   "FWD","DEF","MID","GK","FWD"]

STAGE_ORDER = ["Group Stage","Round of 16","Quarter-Final","Semi-Final","Third Place","Final"]


def build_teams(year=2022):
    """Build 32 teams for 2022 World Cup with real squads."""
    teams = {}
    nation_list = []
    for grp in REAL_GROUPS.values():
        for n in grp:
            if n not in nation_list:
                nation_list.append(n)

    for idx, nation in enumerate(nation_list):
        names = get_player_names(nation)
        code = wm.NATION_FIFA_CODES.get(nation, nation[:3].upper())
        strength = wm.TEAM_STRENGTHS.get(nation, 60)
        players = []
        for i in range(23):
            name = names[i] if i < len(names) else f"{nation}_{i}"
            players.append({
                "player_id": idx * 23 + i + 1,
                "player_name": name,
                "nation": nation,
                "code": code,
                "position": SQUAD_POSITIONS[i],
                "jersey": i + 1,
                "is_goalkeeper": SQUAD_POSITIONS[i] == "GK",
                "is_starting": i < 11,
            })
        teams[nation] = {
            "team_id": idx + 1,
            "nation": nation,
            "code": code,
            "strength": strength,
            "players": players,
        }
    return teams


def simulate_score(home_strength, away_strength):
    """Poisson-based score simulation."""
    diff = home_strength - away_strength
    hg = max(0, int(np.random.poisson(max(0.3, 1.2 + diff * 0.04))))
    ag = max(0, int(np.random.poisson(max(0.3, 1.2 - diff * 0.04))))
    return hg, ag


def generate_ratings(match_id, home_team, away_team, home_score, away_score, home_events, away_events):
    """Generate player ratings for a match."""
    ratings = {}
    for team_dict, side, goals, events in [
        (home_team, "home", home_score, home_events),
        (away_team, "away", away_score, away_events)
    ]:
        # Count goals and assists per player
        player_goals = {p["player_id"]: 0 for p in team_dict["players"]}
        player_assists = {p["player_id"]: 0 for p in team_dict["players"]}
        for e in events:
            if e.get("type") == "goal":
                pid = e.get("player_id")
                if pid in player_goals:
                    player_goals[pid] = player_goals.get(pid, 0) + 1
            if e.get("assist_player_id"):
                aid = int(e["assist_player_id"])
                if aid in player_assists:
                    player_assists[aid] = player_assists.get(aid, 0) + 1

        for p in team_dict["players"]:
            base = np.random.normal(6.5, 0.8)
            base += player_goals.get(p["player_id"], 0) * 1.2
            base += player_assists.get(p["player_id"], 0) * 0.5
            # Win bonus
            if (side == "home" and home_score > away_score) or (side == "away" and away_score > home_score):
                base += 0.3
            base = max(3.0, min(10.0, base))
            minutes = 90
            ratings[p["player_id"]] = {
                "rating": round(base, 2),
                "minutes_played": minutes,
                "goals": player_goals.get(p["player_id"], 0),
                "assists": player_assists.get(p["player_id"], 0),
                "yellow_card": False,
                "red_card": False,
            }
    return ratings


def simulate_group_stage(teams):
    """Simulate group stage with real 2022 groups."""
    data = {"matches": [], "lineups": [], "goals": [], "cards": [],
            "substitutions": [], "penalties": [], "ratings": [],
            "formations": [], "match_details": []}
    match_id = 1
    results = {}  # (home, away) -> (h_score, a_score)

    for group_name, nations in REAL_GROUPS.items():
        print(f"  Group {group_name}: {', '.join(nations)}")
        for i in range(4):
            for j in range(i + 1, 4):
                home = nations[i]
                away = nations[j]
                hs, as_ = simulate_score(teams[home]["strength"], teams[away]["strength"])

                # Generate match events
                ev_data = _generate_match_events(hs, as_, teams[home], teams[away], match_id)
                goals_df, cards_df, subs_df, pens_df, _, match_detail, lineups_df = ev_data

                # Use builder's ratings and lineups
                ratings = ev_data[4]
                lus = lineups_df.to_dict("records") if isinstance(lineups_df, object) else []
                # Ensure lineups have proper format
                if not lus:
                    for team_dict in [teams[home], teams[away]]:
                        for p in team_dict["players"]:
                            lus.append({"match_id": match_id, "team_id": team_dict["team_id"],
                                        "player_id": p["player_id"], "player_name": p["player_name"],
                                        "position": p["position"], "jersey_number": p["jersey"],
                                        "is_starting": p["jersey"] <= 11})

                # Store
                data["matches"].append({"match_id": match_id, "tournament_year": 2022,
                                        "stage": "Group Stage", "home_team": home, "away_team": away,
                                        "home_score": hs, "away_score": as_,
                                        "home_team_id": teams[home]["team_id"],
                                        "away_team_id": teams[away]["team_id"]})
                data["match_details"].append({"match_id": match_id, "extra_time": False,
                                              "penalty_shootout": False,
                                              "home_formation": match_detail["home_formation"], "away_formation": match_detail["away_formation"]})
                data["goals"].extend(goals_df.to_dict("records") if len(goals_df) else [])
                data["cards"].extend(cards_df.to_dict("records") if len(cards_df) else [])
                data["substitutions"].extend(subs_df.to_dict("records") if len(subs_df) else [])
                data["penalties"].extend(pens_df.to_dict("records") if len(pens_df) else [])
                data["lineups"].extend(lus)
                for pid, rd in ratings.items():
                    rd["match_id"] = match_id
                    rd["player_id"] = pid
                    tid = teams[home]["team_id"] if any(p["player_id"]==pid for p in teams[home]["players"]) else teams[away]["team_id"]
                    rd["team_id"] = tid
                    data["ratings"].append(rd)
                data["formations"].append({"match_id": match_id, "team_id": teams[home]["team_id"],
                                           "formation": match_detail["home_formation"], "tactic": "Standard"})
                data["formations"].append({"match_id": match_id, "team_id": teams[away]["team_id"],
                                           "formation": match_detail["away_formation"], "tactic": "Standard"})

                results[(home, away)] = (hs, as_)
                match_id += 1

    return data, results, match_id


def group_standings(results, groups):
    """Compute group standings from results."""
    standings = {}
    for grp_name, nations in groups.items():
        pts = {n: {"pts": 0, "gd": 0, "gf": 0, "ga": 0} for n in nations}
        for i in range(4):
            for j in range(i+1, 4):
                h, a = nations[i], nations[j]
                hs, as_ = results.get((h, a), results.get((a, h), (0,0)))
                if (h, a) not in results:
                    hs, as_ = as_, hs  # swap if match was away-home
                pts[h]["gf"] += hs; pts[h]["ga"] += as_; pts[h]["gd"] += hs - as_
                pts[a]["gf"] += as_; pts[a]["ga"] += hs; pts[a]["gd"] += as_ - hs
                if hs > as_: pts[h]["pts"] += 3
                elif as_ > hs: pts[a]["pts"] += 3
                else: pts[h]["pts"] += 1; pts[a]["pts"] += 1
        sorted_nations = sorted(nations, key=lambda n: (-pts[n]["pts"], -pts[n]["gd"], -pts[n]["gf"]))
        standings[grp_name] = sorted_nations
    return standings


def simulate_knockout(teams, standings, start_match_id):
    """Simulate knockout bracket from group standings."""
    data = {"matches": [], "lineups": [], "goals": [], "cards": [],
            "substitutions": [], "penalties": [], "ratings": [],
            "formations": [], "match_details": []}
    match_id = start_match_id

    # R16 pairings (standard 2022 format)
    r16_pairs = [
        (standings["A"][0], standings["B"][1]),  # 1A vs 2B
        (standings["C"][0], standings["D"][1]),  # 1C vs 2D
        (standings["D"][0], standings["C"][1]),  # 1D vs 2C
        (standings["B"][0], standings["A"][1]),  # 1B vs 2A
        (standings["E"][0], standings["F"][1]),  # 1E vs 2F
        (standings["G"][0], standings["H"][1]),  # 1G vs 2H
        (standings["F"][0], standings["E"][1]),  # 1F vs 2E
        (standings["H"][0], standings["G"][1]),  # 1H vs 2G
    ]

    bracket = [r16_pairs]
    stage_names = ["Round of 16", "Quarter-Final", "Semi-Final", "Final"]

    for stage_idx, stage_name in enumerate(stage_names):
        current_pairs = bracket[-1]
        if stage_idx > 0:
            current_pairs = list(zip(current_pairs[::2], current_pairs[1::2]))
        next_round = []
        print(f"  {stage_name}:")

        for pair in current_pairs:
            home, away = pair
            hs, as_ = simulate_score(teams[home]["strength"], teams[away]["strength"])
            extra_time = False
            penalty_shootout = False
            home_pen, away_pen = 0, 0

            # Draw in knockout -> extra time
            if hs == as_:
                extra_time = True
                # Simulate ET goals
                et_h = np.random.choice([0, 1, 0], p=[0.24, 0.44, 0.32])
                et_a = np.random.choice([0, 1, 0], p=[0.24, 0.44, 0.32])
                hs += et_h
                as_ += et_a

                # Still tied -> penalties
                if hs == as_:
                    penalty_shootout = True
                    pen_shots = _simulate_penalty_shootout(match_id, teams[home], teams[away])
                    home_pen = sum(1 for s in pen_shots if s["team"]=="home" and s["scored"])
                    away_pen = sum(1 for s in pen_shots if s["team"]=="away" and s["scored"])
                    # Add penalty events
                    for pen in pen_shots:
                        data["penalties"].append(pen)

            # Generate events
            ev_data = _generate_match_events(hs, as_, teams[home], teams[away], match_id)
            goals_df, cards_df, subs_df, pens_df, _, match_detail, lineups_df = ev_data

            # Use builder's ratings and lineups
            ratings = ev_data[4]
            lus = lineups_df.to_dict("records") if isinstance(lineups_df, object) else []
            if not lus:
                for team_dict in [teams[home], teams[away]]:
                    for p in team_dict["players"]:
                        lus.append({"match_id": match_id, "team_id": team_dict["team_id"],
                                    "player_id": p["player_id"], "player_name": p["player_name"],
                                    "position": p["position"], "jersey_number": p["jersey"],
                                    "is_starting": p["jersey"] <= 11})

            winner = home if hs > as_ else away
            next_round.append(winner)

            # Store
            data["matches"].append({"match_id": match_id, "tournament_year": 2022,
                                    "stage": stage_name, "home_team": home, "away_team": away,
                                    "home_score": hs, "away_score": as_,
                                    "home_team_id": teams[home]["team_id"],
                                    "away_team_id": teams[away]["team_id"]})
            data["match_details"].append({"match_id": match_id, "extra_time": extra_time,
                                          "penalty_shootout": penalty_shootout,
                                          "home_penalty_score": home_pen, "away_penalty_score": away_pen,
                                          "home_formation": match_detail["home_formation"], "away_formation": match_detail["away_formation"]})
            data["goals"].extend(goals_df.to_dict("records") if len(goals_df) else [])
            data["cards"].extend(cards_df.to_dict("records") if len(cards_df) else [])
            data["substitutions"].extend(subs_df.to_dict("records") if len(subs_df) else [])
            # Don't double-add pens
            if not penalty_shootout:
                data["penalties"].extend(pens_df.to_dict("records") if len(pens_df) else [])
            data["lineups"].extend(lus)
            for pid, rd in ratings.items():
                rd["match_id"] = match_id
                rd["player_id"] = pid
                tid = teams[home]["team_id"] if any(p["player_id"]==pid for p in teams[home]["players"]) else teams[away]["team_id"]
                rd["team_id"] = tid
                data["ratings"].append(rd)
            data["formations"].append({"match_id": match_id, "team_id": teams[home]["team_id"],
                                       "formation": match_detail["home_formation"], "tactic": "Standard"})
            data["formations"].append({"match_id": match_id, "team_id": teams[away]["team_id"],
                                       "formation": match_detail["away_formation"], "tactic": "Standard"})

            et_tag = " (ET)" if extra_time and not penalty_shootout else ""
            pen_tag = f" ({home_pen}-{away_pen} pens)" if penalty_shootout else ""
            print(f"    {home:20s} {hs}-{as_} {away:20s}{et_tag}{pen_tag}")
            match_id += 1

        bracket.append(next_round)

    # Third place match: losers of semi-finals
    sf_losers = [bracket[-2][0], bracket[-2][1]]  # semi losers
    # Wait, bracket[-2] is SF winners, bracket[-3] is QF winners... let me re-think
    # Actually after each round, bracket[-1] is the latest round
    # After SF: bracket = [R16_pairs, QF_pairs, SF_winners]
    # SF_winners = [finalist1, finalist2]
    # SF losers would be the teams that lost in the SF round
    # We need to track this differently
    sf_matches = []  # (home, away) pairs from SF
    print("  Third Place:")
    # Find the semi-final matches
    all_ko_matches = data["matches"]
    sf_matches_list = [m for m in all_ko_matches if m["stage"] == "Semi-Final"]
    if len(sf_matches_list) == 2:
        sf1_loser = sf_matches_list[0]["away_team"] if sf_matches_list[0]["home_score"] > sf_matches_list[0]["away_score"] else sf_matches_list[0]["home_team"]
        sf2_loser = sf_matches_list[1]["away_team"] if sf_matches_list[1]["home_score"] > sf_matches_list[1]["away_score"] else sf_matches_list[1]["home_team"]
        home3, away3 = sf1_loser, sf2_loser
        hs3, as_3 = simulate_score(teams[home3]["strength"], teams[away3]["strength"])

        ev_data3 = _generate_match_events(hs3, as_3, teams[home3], teams[away3], match_id)
        goals_df3, cards_df3, subs_df3, pens_df3, _, match_detail3, third_lu_df = ev_data3
        ratings3 = ev_data3[4]
        lus3 = third_lu_df.to_dict("records") if isinstance(third_lu_df, object) else []
        if not lus3:
            for td in [teams[home3], teams[away3]]:
                for p in td["players"]:
                    lus3.append({"match_id": match_id, "team_id": td["team_id"],
                                "player_id": p["player_id"], "player_name": p["player_name"],
                                "position": p["position"], "jersey_number": p["jersey"],
                                "is_starting": p["jersey"] <= 11})

        data["matches"].append({"match_id": match_id, "tournament_year": 2022,
                                "stage": "Third Place", "home_team": home3, "away_team": away3,
                                "home_score": hs3, "away_score": as_3,
                                "home_team_id": teams[home3]["team_id"],
                                "away_team_id": teams[away3]["team_id"]})
        data["match_details"].append({"match_id": match_id, "extra_time": False, "penalty_shootout": False,
                                      "home_formation": match_detail3["home_formation"], "away_formation": match_detail3["away_formation"]})
        data["goals"].extend(goals_df3.to_dict("records") if len(goals_df3) else [])
        data["cards"].extend(cards_df3.to_dict("records") if len(cards_df3) else [])
        data["substitutions"].extend(subs_df3.to_dict("records") if len(subs_df3) else [])
        data["penalties"].extend(pens_df3.to_dict("records") if len(pens_df3) else [])
        data["lineups"].extend(lus3)
        for pid, rd in ratings3.items():
            rd["match_id"] = match_id
            rd["player_id"] = pid
            tid = teams[home3]["team_id"] if any(p["player_id"]==pid for p in teams[home3]["players"]) else teams[away3]["team_id"]
            rd["team_id"] = tid
            data["ratings"].append(rd)
        data["formations"].append({"match_id": match_id, "team_id": teams[home3]["team_id"],
                                   "formation": match_detail3["home_formation"], "tactic": "Standard"})
        data["formations"].append({"match_id": match_id, "team_id": teams[away3]["team_id"],
                                   "formation": match_detail3["away_formation"], "tactic": "Standard"})
        print(f"    {home3:20s} {hs3}-{as_3} {away3}")
        match_id += 1

    return data, match_id


def compute_awards(data, teams):
    """Compute Golden Boot, Ball, Glove, Young Player, Most Assists from simulation."""
    goals_df = pd.DataFrame(data["goals"]) if data["goals"] else pd.DataFrame(columns=["player_id","player_name","team","assist_player_id","assist_name"])
    ratings_df = pd.DataFrame(data["ratings"]) if data["ratings"] else pd.DataFrame()

    # Golden Boot
    if len(goals_df) > 0:
        gs = goals_df.groupby(["player_id","player_name"]).size().reset_index(name="goals").sort_values("goals", ascending=False)
        gs_top = gs.head(5)

        # Map to team
        inverse_team_map = {}
        for n, t in teams.items():
            for p in t["players"]:
                inverse_team_map[p["player_id"]] = n
        gs_top = gs_top.copy()
        gs_top["team"] = gs_top["player_id"].map(inverse_team_map)
    else:
        gs_top = pd.DataFrame()

    # Most Assists
    if len(goals_df) > 0 and "assist_player_id" in goals_df.columns:
        asst = goals_df.dropna(subset=["assist_player_id"]).copy()
        if len(asst) > 0:
            asst["assist_player_id"] = asst["assist_player_id"].astype(int)
            as_top = asst.groupby(["assist_player_id","assist_name"]).size().reset_index(name="assists").sort_values("assists", ascending=False).head(5)
            inverse_team_map_2 = {}
            for n, t in teams.items():
                for p in t["players"]:
                    inverse_team_map_2[p["player_id"]] = n
            as_top["team"] = as_top["assist_player_id"].map(inverse_team_map_2)
        else:
            as_top = pd.DataFrame()
    else:
        as_top = pd.DataFrame()

    # Golden Ball: highest avg rating (min 270 min)
    if len(ratings_df) > 0:
        r_agg = ratings_df.groupby("player_id").agg(
            avg_rating=("rating","mean"), mins=("minutes_played","sum"),
            g=("goals","sum"), a=("assists","sum")
        ).reset_index()
        r_agg = r_agg[r_agg["mins"] >= 180].sort_values("avg_rating", ascending=False)
        r_agg_top = r_agg.head(5).copy()
        inverse_map = {}
        for n, t in teams.items():
            for p in t["players"]:
                inverse_map[p["player_id"]] = n
        # Map names
        names_map = {}
        for n, t in teams.items():
            for p in t["players"]:
                names_map[p["player_id"]] = p["player_name"]
        r_agg_top["team"] = r_agg_top["player_id"].map(inverse_map)
        r_agg_top["name"] = r_agg_top["player_id"].map(names_map)
    else:
        r_agg_top = pd.DataFrame()

    # Golden Glove: top GK rating
    gk_ids = {}
    for n, t in teams.items():
        for p in t["players"]:
            if p["position"] == "GK":
                gk_ids[p["player_id"]] = n
    if len(ratings_df) > 0:
        gk_ratings = ratings_df[ratings_df["player_id"].isin(gk_ids.keys())]
        if len(gk_ratings) > 0:
            gk_agg = gk_ratings.groupby("player_id").agg(
                avg_rating=("rating","mean"), mins=("minutes_played","sum")
            ).reset_index()
            gk_agg = gk_agg[gk_agg["mins"] >= 270].sort_values("avg_rating", ascending=False)
            gk_top = gk_agg.head(3).copy()
            gk_top["team"] = gk_top["player_id"].map(gk_ids)
            names_map_gk = {}
            for n, t in teams.items():
                for p in t["players"]:
                    names_map_gk[p["player_id"]] = p["player_name"]
            gk_top["name"] = gk_top["player_id"].map(names_map_gk)
        else:
            gk_top = pd.DataFrame()
    else:
        gk_top = pd.DataFrame()

    return {
        "golden_boot": gs_top.to_dict("records") if len(gs_top) > 0 else [],
        "most_assists": as_top.to_dict("records") if len(as_top) > 0 else [],
        "golden_ball": r_agg_top.to_dict("records") if len(r_agg_top) > 0 else [],
        "golden_glove": gk_top.to_dict("records") if len(gk_top) > 0 else [],
    }


def real_awards():
    """Return real 2022 World Cup award winners."""
    return {
        "golden_boot": [{"player_name": "Kylian Mbappe", "team": "France", "goals": 8}],
        "golden_ball": [{"player_name": "Lionel Messi", "team": "Argentina"}],
        "golden_glove": [{"player_name": "Emiliano Martinez", "team": "Argentina"}],
        "best_young_player": [{"player_name": "Enzo Fernandez", "team": "Argentina"}],
        "most_assists": [{"player_name": "Lionel Messi", "team": "Argentina", "assists": 3}],
    }


def compare_results(data, teams):
    """Compare simulated results vs real 2022 results."""
    comparisons = []

    # Match-level comparison
    for m in data["matches"]:
        h, a = m["home_team"], m["away_team"]
        key = (h, a)
        key_rev = (a, h)
        real = REAL_RESULTS.get(key) or REAL_RESULTS.get(key_rev)
        if real:
            real_h, real_a = real
            sim_h, sim_a = m["home_score"], m["away_score"]
            sim_winner = 1 if sim_h > sim_a else (0 if sim_h == sim_a else -1)
            real_winner = 1 if real_h > real_a else (0 if real_h == real_a else -1)
            exact = (sim_h == real_h and sim_a == real_a)
            outcome = (sim_winner == real_winner)

            comparisons.append({
                "home": h, "away": a, "stage": m["stage"],
                "sim_score": f"{sim_h}-{sim_a}", "real_score": f"{real_h}-{real_a}",
                "exact_match": exact,
                "outcome_match": outcome,
            })

    # Build accuracy stats
    total = len(comparisons)
    exact_correct = sum(1 for c in comparisons if c["exact_match"])
    outcome_correct = sum(1 for c in comparisons if c["outcome_match"])

    # Group stage only
    gs_comp = [c for c in comparisons if c["stage"] == "Group Stage"]
    gs_exact = sum(1 for c in gs_comp if c["exact_match"])
    gs_outcome = sum(1 for c in gs_comp if c["outcome_match"])

    # Knockout only
    ko_comp = [c for c in comparisons if c["stage"] != "Group Stage"]

    # Winner comparison
    sim_final = [m for m in data["matches"] if m["stage"] == "Final"]
    sim_winner_nation = None
    if sim_final:
        f = sim_final[0]
        sim_winner_nation = f["home_team"] if f["home_score"] > f["away_score"] else f["away_team"]

    # Bracket accuracy
    r16_pairs = [(c["home"], c["away"]) for c in comparisons if c["stage"] == "Round of 16"]

    return {
        "total_matches": total,
        "exact_score_accuracy": round(exact_correct / total * 100, 1) if total > 0 else 0,
        "outcome_accuracy": round(outcome_correct / total * 100, 1) if total > 0 else 0,
        "group_stage": {
            "matches": len(gs_comp),
            "exact_accuracy": round(gs_exact / len(gs_comp) * 100, 1) if gs_comp else 0,
            "outcome_accuracy": round(gs_outcome / len(gs_comp) * 100, 1) if gs_comp else 0,
        },
        "knockout_matches": len(ko_comp),
        "simulated_winner": sim_winner_nation,
        "real_winner": "Argentina",
        "winner_correct": sim_winner_nation == "Argentina",
    }


def run():
    print("=" * 70)
    print("   2022 FIFA WORLD CUP REPLAY")
    print("=" * 70)

    print("\nBuilding teams...")
    teams = build_teams(2022)
    print(f"  {len(teams)} teams built")

    print("\n=== GROUP STAGE ===")
    gs_data, results, match_id = simulate_group_stage(teams)

    print("\nComputing group standings...")
    standings = group_standings(results, REAL_GROUPS)
    for grp, nations in standings.items():
        print(f"  Group {grp}: {', '.join(nations)}")

    print("\n=== KNOCKOUT STAGE ===")
    ko_data, _ = simulate_knockout(teams, standings, match_id)

    # Merge data
    all_data = {k: gs_data[k] + ko_data.get(k, []) for k in gs_data}

    print("\n=== AWARDS ===")
    awards = compute_awards(all_data, teams)
    for award, entries in awards.items():
        if entries:
            name = (entries[0].get("player_name","") or entries[0].get("name","") or
                    entries[0].get("assist_name",""))
            print(f"  {award}: {name} ({entries[0].get('team','')})")

    print("\n=== COMPARISON VS REAL RESULTS ===")
    comp = compare_results(all_data, teams)
    print(f"  Total matches: {comp['total_matches']}")
    print(f"  Exact score accuracy: {comp['exact_score_accuracy']}%")
    print(f"  Outcome accuracy: {comp['outcome_accuracy']}%")
    print(f"  Group stage exact: {comp['group_stage']['exact_accuracy']}%")
    print(f"  Group stage outcome: {comp['group_stage']['outcome_accuracy']}%")
    print(f"  Knockout matches: {comp['knockout_matches']}")
    print(f"  Simulated winner: {comp['simulated_winner']}")
    print(f"  Real winner: {comp['real_winner']}")
    print(f"  Winner correct: {comp['winner_correct']}")

    # Real awards comparison
    real_a = real_awards()
    print("\n=== AWARDS COMPARISON ===")
    for award in ["golden_boot", "golden_ball", "golden_glove", "most_assists"]:
        sim_winner = awards.get(award, [{}])[0] if awards.get(award) else {}
        real_winner_entry = real_a.get(award, [{}])[0]
        sim_name = sim_winner.get("player_name","") or sim_winner.get("name","") or sim_winner.get("assist_name","")
        real_name = real_winner_entry.get("player_name","")
        match = sim_name.lower().split()[-1] in real_name.lower() if sim_name and real_name else False
        print(f"  {award:20s}: SIM={sim_name:25s} vs REAL={real_name:25s} {'MATCH' if match else 'DIFF'}")

    # Save full report
    report = {
        "tournament": "2022 FIFA World Cup Replay",
        "teams": len(teams),
        "total_matches": comp["total_matches"],
        "groups": {g: {"teams": n, "standings": standings[g]} for g, n in REAL_GROUPS.items()},
        "comparison": {
            "exact_score_accuracy_pct": comp["exact_score_accuracy"],
            "outcome_accuracy_pct": comp["outcome_accuracy"],
            "group_stage_exact_pct": comp["group_stage"]["exact_accuracy"],
            "group_stage_outcome_pct": comp["group_stage"]["outcome_accuracy"],
            "knockout_matches": comp["knockout_matches"],
            "simulated_winner": comp["simulated_winner"],
            "real_winner": comp["real_winner"],
            "winner_correct": comp["winner_correct"],
        },
        "awards_simulated": {
            a: (e[0] if e else {}) for a, e in awards.items()
        },
        "awards_real": real_a,
    }

    out_path = OUT / "replay_2022_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to {out_path}")

    return all_data, comp, awards


if __name__ == "__main__":
    run()
