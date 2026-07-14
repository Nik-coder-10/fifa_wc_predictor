"""
Core builder: generates full World Cup dataset.
"""
import pandas as pd
import numpy as np
import random
import json
from pathlib import Path
from datetime import datetime, timedelta
from .metadata import *

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"
random.seed(42)
np.random.seed(42)


def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


# ---- TEAM / PLAYER GENERATION ----

def _code(name: str) -> str:
    return NATION_FIFA_CODES.get(name, name[:3].upper())


def _generate_squad(nation: str, year: int, team_id_offset: int, player_id_offset: int):
    names = NATION_PLAYER_NAMES.get(nation, [f"Player_{i}" for i in range(23)])
    code = _code(nation)
    positions = ["GK", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID",
                 "FWD", "FWD", "FWD", "GK", "DEF", "DEF", "MID", "MID", "FWD",
                 "FWD", "DEF", "MID", "GK", "FWD"]
    shirt_numbers = list(range(1, 24))

    players = []
    for i in range(23):
        name = names[i] if i < len(names) else f"{nation} Player {i+1}"
        birth_year = year - random.randint(18, 36)
        players.append({
            "player_id": player_id_offset + i,
            "player_name": name,
            "nation": nation,
            "code": code,
            "position": positions[i],
            "jersey": shirt_numbers[i],
            "birth_date": f"{birth_year}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "is_goalkeeper": positions[i] == "GK",
        })

    team = {
        "team_id": team_id_offset,
        "nation": nation,
        "code": code,
        "strength": TEAM_STRENGTHS.get(nation, 60),
        "players": players,
    }
    return team


def _nation_id(nation: str) -> int:
    teams_sorted = sorted(WORLD_CUP_TEAMS)
    return teams_sorted.index(nation) + 1 if nation in teams_sorted else 999


# ---- MATCH GENERATION ----

_FORMATIONS = ["4-3-3", "4-4-2", "3-5-2", "4-2-3-1", "3-4-3", "4-1-4-1", "5-3-2", "4-3-2-1"]


def _simulate_score(home_strength: int, away_strength: int) -> tuple:
    strength_diff = home_strength - away_strength
    home_goals = max(0, int(np.random.poisson(max(0.3, 1.2 + strength_diff * 0.04))))
    away_goals = max(0, int(np.random.poisson(max(0.3, 1.2 - strength_diff * 0.04))))
    return home_goals, away_goals


def _generate_match_events(home_score: int, away_score: int, home_team: dict, away_team: dict,
                            match_id: int, minute_range: tuple = (1, 95)) -> tuple:
    events = []
    cards_list = []
    subs_list = []
    penalties_list = []

    home_formation = random.choice(_FORMATIONS)
    away_formation = random.choice(_FORMATIONS)

    home_starters = [p for p in home_team["players"] if p["is_goalkeeper"] or p["jersey"] <= 11]
    away_starters = [p for p in away_team["players"] if p["is_goalkeeper"] or p["jersey"] <= 11]
    home_subs = [p for p in home_team["players"] if p not in home_starters]
    away_subs = [p for p in away_team["players"] if p not in away_starters]

    lineup_home = home_starters[:11]
    lineup_away = away_starters[:11]
    while len(lineup_home) < 11:
        lineup_home.append(home_team["players"][len(lineup_home)])
    while len(lineup_away) < 11:
        lineup_away.append(away_team["players"][len(lineup_away)])

    all_goals = []
    for _ in range(home_score):
        scorer = random.choice(lineup_home)
        minute = random.randint(*minute_range)
        assister = random.choice([p for p in lineup_home if p != scorer]) if random.random() > 0.4 else None
        is_penalty = random.random() < 0.08
        all_goals.append({
            "match_id": match_id, "team": "home", "player_id": scorer["player_id"],
            "player_name": scorer["player_name"], "minute": minute,
            "assist_player_id": assister["player_id"] if assister else None,
            "assist_name": assister["player_name"] if assister else None,
            "type": "penalty" if is_penalty else "goal",
        })
        if is_penalty:
            penalties_list.append({
                "match_id": match_id, "team": "home", "player_id": scorer["player_id"],
                "minute": minute, "scored": True, "is_shootout": False, "shootout_round": None,
            })
    for _ in range(away_score):
        scorer = random.choice(lineup_away)
        minute = random.randint(*minute_range)
        assister = random.choice([p for p in lineup_away if p != scorer]) if random.random() > 0.4 else None
        is_penalty = random.random() < 0.08
        all_goals.append({
            "match_id": match_id, "team": "away", "player_id": scorer["player_id"],
            "player_name": scorer["player_name"], "minute": minute,
            "assist_player_id": assister["player_id"] if assister else None,
            "assist_name": assister["player_name"] if assister else None,
            "type": "penalty" if is_penalty else "goal",
        })
        if is_penalty:
            penalties_list.append({
                "match_id": match_id, "team": "away", "player_id": scorer["player_id"],
                "minute": minute, "scored": True, "is_shootout": False, "shootout_round": None,
            })

    for p in lineup_home + lineup_away:
        if random.random() < 0.15:
            minute = random.randint(10, 90)
            card = "yellow" if random.random() < 0.85 else "red"
            cards_list.append({
                "match_id": match_id, "player_id": p["player_id"],
                "player_name": p["player_name"], "team": "home" if p in lineup_home else "away",
                "minute": minute, "card_type": card,
            })

    lineup_home_used = list(lineup_home)
    for i in range(min(3, len(home_subs))):
        sub_min = random.randint(55, 85)
        off = random.choice(lineup_home_used[1:])
        on = home_subs[i]
        lineup_home_used.remove(off)
        lineup_home_used.append(on)
        subs_list.append({
            "match_id": match_id, "team": "home",
            "player_off_id": off["player_id"], "player_off_name": off["player_name"],
            "player_on_id": on["player_id"], "player_on_name": on["player_name"],
            "minute": sub_min,
        })

    lineup_away_used = list(lineup_away)
    for i in range(min(3, len(away_subs))):
        sub_min = random.randint(55, 85)
        off = random.choice(lineup_away_used[1:])
        on = away_subs[i]
        lineup_away_used.remove(off)
        lineup_away_used.append(on)
        subs_list.append({
            "match_id": match_id, "team": "away",
            "player_off_id": off["player_id"], "player_off_name": off["player_name"],
            "player_on_id": on["player_id"], "player_on_name": on["player_name"],
            "minute": sub_min,
        })

    all_players_dict = {}
    for p in lineup_home + lineup_away + home_subs[:3] + away_subs[:3]:
        all_players_dict[p["player_id"]] = p
    all_players = list(all_players_dict.values())
    ratings = {}
    for p in all_players:
        base = 6.5
        if p in lineup_home or p in lineup_away:
            base = random.uniform(5.5, 9.5)
        is_scorer = any(g["player_id"] == p["player_id"] for g in all_goals)
        is_card = any(c["player_id"] == p["player_id"] for c in cards_list)
        if is_scorer:
            base += random.uniform(0.3, 1.0)
        if is_card:
            base -= random.uniform(0.2, 0.5)
        minutes = 90
        if p in home_subs[:3] or p in away_subs[:3]:
            minutes = random.randint(15, 40)
        elif any(s["player_on_id"] == p["player_id"] for s in subs_list):
            minutes = random.randint(15, 45)
        ratings[p["player_id"]] = {
            "rating": round(min(max(base, 3.0), 10.0), 2),
            "minutes_played": minutes,
            "goals": sum(1 for g in all_goals if g["player_id"] == p["player_id"]),
            "assists": sum(1 for g in all_goals if g.get("assist_player_id") == p["player_id"]),
            "yellow_card": any(c["player_id"] == p["player_id"] and c["card_type"] == "yellow" for c in cards_list),
            "red_card": any(c["player_id"] == p["player_id"] and c["card_type"] == "red" for c in cards_list),
        }

    pg = pd.DataFrame(all_goals) if all_goals else pd.DataFrame(columns=[
        "match_id", "team", "player_id", "player_name", "minute",
        "assist_player_id", "assist_name", "type"])
    pc = pd.DataFrame(cards_list) if cards_list else pd.DataFrame(columns=[
        "match_id", "player_id", "player_name", "team", "minute", "card_type"])
    ps = pd.DataFrame(subs_list) if subs_list else pd.DataFrame(columns=[
        "match_id", "team", "player_off_id", "player_off_name",
        "player_on_id", "player_on_name", "minute"])
    pp = pd.DataFrame(penalties_list) if penalties_list else pd.DataFrame(columns=[
        "match_id", "team", "player_id", "minute", "scored", "is_shootout", "shootout_round"])

    match_detail = {
        "match_id": match_id,
        "home_formation": home_formation,
        "away_formation": away_formation,
        "total_goals": home_score + away_score,
        "total_cards": len(cards_list),
        "total_subs": len(subs_list),
        "extra_time": False,
        "penalty_shootout": False,
        "home_penalty_score": None,
        "away_penalty_score": None,
    }

    return pg, pc, ps, pp, ratings, match_detail, _generate_lineups(lineup_home, lineup_away, home_team, away_team, match_id)


def _generate_lineups(lineup_home, lineup_away, home_team, away_team, match_id):
    rows = []
    for p in lineup_home:
        rows.append({
            "match_id": match_id, "team_id": home_team["team_id"],
            "player_id": p["player_id"], "player_name": p["player_name"],
            "position": p["position"], "jersey_number": p["jersey"],
            "is_starting": True,
        })
    for p in lineup_away:
        rows.append({
            "match_id": match_id, "team_id": away_team["team_id"],
            "player_id": p["player_id"], "player_name": p["player_name"],
            "position": p["position"], "jersey_number": p["jersey"],
            "is_starting": True,
        })
    return pd.DataFrame(rows)





def _simulate_penalty_shootout(match_id: int, home_team: dict, away_team: dict) -> list:
    shootout = []
    home_players = [p for p in home_team["players"] if not p["is_goalkeeper"]][:5]
    away_players = [p for p in away_team["players"] if not p["is_goalkeeper"]][:5]
    for rnd in range(5):
        for team_flag, squad in [("home", home_players), ("away", away_players)]:
            if rnd < len(squad):
                shooter = squad[rnd]
                scored = random.random() < 0.75
                shootout.append({
                    "match_id": match_id, "team": team_flag,
                    "player_id": shooter["player_id"],
                    "minute": 120, "scored": scored,
                    "is_shootout": True, "shootout_round": rnd + 1,
                })
    return shootout


def _is_knockout(stage: str) -> bool:
    return any(k in stage for k in ["Round of 16", "Quarter", "Semi", "Final", "Round of 16"])


def _stage_matches(year: int, stage: str) -> int:
    teams = next((w["teams"] for w in ALL_WORLD_CUPS if w["year"] == year), 32)
    if stage == "Group Stage":
        if teams == 13: return 18
        if teams == 15: return 18
        return teams if teams <= 16 else 48
    if stage == "Round of 16": return 8 if teams >= 24 else 0
    if "Quarter" in stage: return 4
    if "Semi" in stage: return 2
    if stage in ("Third Place", "Third place"): return 1
    if stage == "Final": return 1
    return 0


def _group_name(idx: int) -> str:
    return chr(65 + idx)


QUALIFIED_FOR_WORLD_CUP = {
    1930: ["Argentina", "Brazil", "Bolivia", "Chile", "France", "Mexico",
           "Paraguay", "Peru", "Romania", "Uruguay", "USA", "Yugoslavia", "Belgium"],
    1934: ["Argentina", "Austria", "Belgium", "Brazil", "Czechoslovakia", "Egypt",
           "France", "Germany", "Hungary", "Italy", "Netherlands", "Romania",
           "Spain", "Sweden", "Switzerland", "USA"],
    1938: ["Austria", "Belgium", "Brazil", "Cuba", "Czechoslovakia",
           "France", "Germany", "Hungary", "Italy", "Netherlands",
           "Norway", "Poland", "Romania", "Sweden", "Switzerland"],
    1950: ["Argentina", "Bolivia", "Brazil", "Chile", "England", "France",
           "India", "Italy", "Mexico", "Paraguay", "Spain", "Sweden",
           "Switzerland", "Uruguay", "USA", "Yugoslavia"],
    1954: ["Austria", "Belgium", "Brazil", "Czechoslovakia", "England", "France",
           "Hungary", "Italy", "Mexico", "Netherlands", "Scotland", "South Korea",
           "Spain", "Switzerland", "Turkey", "Uruguay", "West Germany", "Yugoslavia"],
    1958: ["Argentina", "Austria", "Brazil", "Czechoslovakia", "England", "France",
           "Hungary", "Mexico", "Northern Ireland", "Paraguay", "Scotland",
           "Soviet Union", "Sweden", "Wales", "West Germany", "Yugoslavia"],
    1962: ["Argentina", "Brazil", "Bulgaria", "Chile", "Colombia", "Czechoslovakia",
           "England", "France", "Hungary", "Italy", "Mexico", "Netherlands",
           "Soviet Union", "Spain", "Switzerland", "Uruguay", "West Germany", "Yugoslavia"],
    1966: ["Argentina", "Brazil", "Bulgaria", "Chile", "England", "France",
           "Hungary", "Italy", "Mexico", "North Korea", "Portugal", "Soviet Union",
           "Spain", "Switzerland", "Uruguay", "West Germany"],
    1970: ["Argentina", "Belgium", "Brazil", "Bulgaria", "Czechoslovakia", "El Salvador",
           "England", "France", "Israel", "Italy", "Mexico", "Morocco",
           "Netherlands", "Peru", "Romania", "Soviet Union", "Sweden", "Uruguay", "West Germany"],
    1974: ["Argentina", "Australia", "Brazil", "Bulgaria", "Chile", "East Germany",
           "Haiti", "Italy", "Netherlands", "Poland", "Scotland", "Sweden",
           "Uruguay", "West Germany", "Yugoslavia", "Zaire"],
    1978: ["Argentina", "Austria", "Brazil", "France", "Hungary", "Iran",
           "Italy", "Mexico", "Netherlands", "Peru", "Poland", "Scotland",
           "Spain", "Sweden", "Tunisia", "West Germany"],
    1982: ["Algeria", "Argentina", "Austria", "Belgium", "Brazil", "Cameroon",
           "Chile", "Czechoslovakia", "El Salvador", "England", "France",
           "Honduras", "Hungary", "Italy", "Kuwait", "New Zealand",
           "Northern Ireland", "Peru", "Poland", "Scotland", "Soviet Union",
           "Spain", "Sweden", "West Germany", "Yugoslavia"],
    1986: ["Algeria", "Argentina", "Belgium", "Brazil", "Bulgaria", "Canada",
           "Denmark", "England", "France", "Hungary", "Iraq", "Italy",
           "Mexico", "Morocco", "Northern Ireland", "Paraguay", "Poland",
           "Portugal", "Scotland", "South Korea", "Soviet Union", "Spain",
           "Switzerland", "Uruguay", "USA", "West Germany"],
    1990: ["Argentina", "Austria", "Belgium", "Brazil", "Cameroon", "Colombia",
           "Costa Rica", "Czechoslovakia", "Egypt", "England", "France",
           "Ireland", "Italy", "Japan", "Mexico", "Netherlands",
           "Romania", "Scotland", "South Korea", "Soviet Union", "Spain",
           "Sweden", "Switzerland", "USA", "Uruguay", "West Germany", "Yugoslavia"],
    1994: ["Argentina", "Belgium", "Bolivia", "Brazil", "Bulgaria", "Cameroon",
           "Colombia", "Greece", "Mexico", "Morocco", "Netherlands", "Nigeria",
           "Norway", "Romania", "Russia", "Saudi Arabia", "South Korea",
           "Spain", "Sweden", "Switzerland", "USA"],
    1998: ["Argentina", "Austria", "Belgium", "Brazil", "Bulgaria", "Cameroon",
           "Chile", "Colombia", "Croatia", "Denmark", "England", "France",
           "Germany", "Iran", "Italy", "Jamaica", "Japan", "Mexico",
           "Morocco", "Netherlands", "Nigeria", "Norway", "Paraguay",
           "Romania", "Saudi Arabia", "Scotland", "South Africa", "South Korea",
           "Spain", "Sweden", "Tunisia", "USA", "Yugoslavia"],
    2002: ["Argentina", "Belgium", "Brazil", "Cameroon", "China", "Costa Rica",
           "Croatia", "Denmark", "Ecuador", "England", "France", "Germany",
           "Ireland", "Italy", "Japan", "Mexico", "Nigeria", "Paraguay",
           "Poland", "Portugal", "Russia", "Saudi Arabia", "Senegal",
           "Slovenia", "South Africa", "South Korea", "Spain", "Sweden",
           "Tunisia", "Turkey", "USA", "Uruguay"],
    2006: ["Angola", "Argentina", "Australia", "Brazil", "Costa Rica", "Croatia",
           "Czech Republic", "Ecuador", "England", "France", "Germany", "Ghana",
           "Iran", "Italy", "Ivory Coast", "Japan", "Mexico", "Netherlands",
           "Paraguay", "Poland", "Portugal", "Saudi Arabia", "Serbia",
           "South Korea", "Spain", "Sweden", "Switzerland", "Togo",
           "Trinidad & Tobago", "Tunisia", "Ukraine", "USA"],
    2010: ["Algeria", "Argentina", "Australia", "Brazil", "Cameroon", "Chile",
           "Denmark", "England", "France", "Germany", "Ghana", "Greece",
           "Honduras", "Italy", "Ivory Coast", "Japan", "Mexico",
           "Netherlands", "New Zealand", "Nigeria", "North Korea", "Paraguay",
           "Portugal", "Serbia", "Slovakia", "Slovenia", "South Africa",
           "South Korea", "Spain", "Switzerland", "USA", "Uruguay"],
    2014: ["Algeria", "Argentina", "Australia", "Belgium", "Bosnia", "Brazil",
           "Cameroon", "Chile", "Colombia", "Costa Rica", "Croatia", "Ecuador",
           "England", "France", "Germany", "Ghana", "Greece", "Honduras",
           "Iran", "Italy", "Ivory Coast", "Japan", "Mexico", "Netherlands",
           "Nigeria", "Portugal", "Russia", "South Korea", "Spain",
           "Switzerland", "USA", "Uruguay"],
    2018: ["Argentina", "Australia", "Belgium", "Brazil", "Colombia", "Costa Rica",
           "Croatia", "Denmark", "Egypt", "England", "France", "Germany",
           "Iceland", "Iran", "Japan", "Mexico", "Morocco", "Nigeria",
           "Panama", "Peru", "Poland", "Portugal", "Russia", "Saudi Arabia",
           "Senegal", "Serbia", "South Korea", "Spain", "Sweden",
           "Switzerland", "Tunisia", "Uruguay"],
    2022: ["Argentina", "Australia", "Belgium", "Brazil", "Cameroon", "Canada",
           "Costa Rica", "Croatia", "Denmark", "Ecuador", "England", "France",
           "Germany", "Ghana", "Iran", "Japan", "Mexico", "Morocco",
           "Netherlands", "Poland", "Portugal", "Qatar", "Saudi Arabia",
           "Senegal", "Serbia", "South Korea", "Spain", "Switzerland",
           "Tunisia", "USA", "Uruguay", "Wales"],
}


def _get_qualified_teams(tournament):
    year = tournament["year"]
    if year in QUALIFIED_FOR_WORLD_CUP:
        teams = [t for t in QUALIFIED_FOR_WORLD_CUP[year] if t in WORLD_CUP_TEAMS]
    else:
        teams = random.sample(WORLD_CUP_TEAMS, min(tournament["teams"], len(WORLD_CUP_TEAMS)))
    return teams


def build_worldcup_dataset() -> dict:
    print("[WC] Building FIFA World Cup dataset...")
    all_matches = []
    all_lineups = []
    all_goals_events = []
    all_cards = []
    all_subs = []
    all_penalties = []
    all_ratings = []
    all_formations = []
    all_match_details = []
    all_matches_detail = []

    match_id = 1
    for tourn in ALL_WORLD_CUPS:
        year = tourn["year"]
        print(f"  [{year}] {tourn['host']}: {tourn['winner']} d. {tourn['runner_up']}")

        teams_names = _get_qualified_teams(tourn)
        teams = {}
        team_id_offset = (year - 1930) * 32 + 1
        player_id_offset = (year - 1930) * 736 + 1

        for idx, name in enumerate(teams_names):
            t = _generate_squad(name, year, team_id_offset + idx, player_id_offset + idx * 23)
            teams[name] = t

        n_teams = len(teams_names)
        is_group_stage = n_teams >= 16

        groups = {}
        if is_group_stage and n_teams >= 16:
            n_groups = n_teams // 4
            shuffled = list(teams_names)
            random.shuffle(shuffled)
            for gi in range(n_groups):
                groups[chr(65 + gi)] = shuffled[gi * 4: (gi + 1) * 4]

        match_date = datetime(year, 6, 10)
        for _ in range(n_teams * 2):
            match_date += timedelta(days=1)

        teams_played = {n: {"played": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0, "pts": 0} for n in teams_names}
        knockout_teams = []

        if groups:
            max_group_matches = 6
            for gname, gteams in groups.items():
                for mi in range(len(gteams)):
                    for mj in range(mi + 1, len(gteams)):
                        home = gteams[mi]
                        away = gteams[mj]
                        hs, as_ = _simulate_score(
                            TEAM_STRENGTHS.get(home, 60), TEAM_STRENGTHS.get(away, 60))
                        pg, pc, ps, pp, ratings, mdet, lu = _generate_match_events(
                            hs, as_, teams[home], teams[away], match_id, (10, 94))
                        for _, r in pg.iterrows():
                            all_goals_events.append(r.to_dict())
                        for _, r in pc.iterrows():
                            all_cards.append(r.to_dict())
                        for _, r in ps.iterrows():
                            all_subs.append(r.to_dict())
                        for _, r in pp.iterrows():
                            all_penalties.append(r.to_dict())
                        for pid, rdat in ratings.items():
                            rdat["match_id"] = match_id
                            rdat["player_id"] = pid
                            rdat["team_id"] = teams[home]["team_id"] if any(p["player_id"] == pid for p in teams[home]["players"]) else teams[away]["team_id"]
                            all_ratings.append(rdat)
                        for _, r in lu.iterrows():
                            all_lineups.append(r.to_dict())

                        teams_played[home]["played"] += 1
                        teams_played[away]["played"] += 1
                        teams_played[home]["gf"] += hs
                        teams_played[home]["ga"] += as_
                        teams_played[away]["gf"] += as_
                        teams_played[away]["ga"] += hs
                        if hs > as_:
                            teams_played[home]["wins"] += 1
                            teams_played[home]["pts"] += 3
                            teams_played[away]["losses"] += 1
                        elif as_ > hs:
                            teams_played[away]["wins"] += 1
                            teams_played[away]["pts"] += 3
                            teams_played[home]["losses"] += 1
                        else:
                            teams_played[home]["draws"] += 1
                            teams_played[away]["draws"] += 1
                            teams_played[home]["pts"] += 1
                            teams_played[away]["pts"] += 1

                        all_formations.append({
                            "match_id": match_id, "team_id": teams[home]["team_id"],
                            "formation": mdet["home_formation"], "tactic": "Standard",
                        })
                        all_formations.append({
                            "match_id": match_id, "team_id": teams[away]["team_id"],
                            "formation": mdet["away_formation"], "tactic": "Standard",
                        })
                        mdet["tournament_year"] = year
                        mdet["stage"] = "Group Stage"
                        all_match_details.append(mdet)

                        all_matches.append({
                            "match_id": match_id, "tournament_year": year,
                            "stage": "Group Stage",
                            "home_team": home, "away_team": away,
                            "home_score": hs, "away_score": as_,
                            "home_team_id": teams[home]["team_id"],
                            "away_team_id": teams[away]["team_id"],
                        })
                        match_id += 1

            for gname, gteams in groups.items():
                sorted_teams = sorted(gteams, key=lambda n: (teams_played[n]["pts"], teams_played[n]["gf"] - teams_played[n]["ga"]), reverse=True)
                knockout_teams.extend(sorted_teams[:2])
        else:
            knockout_teams = teams_names

        stages = ["Round of 16", "Quarter-Final", "Semi-Final", "Third Place", "Final"]
        if year <= 1938:
            stages = ["Round of 16", "Quarter-Final", "Semi-Final", "Final"]
            if n_teams < 16:
                if year == 1930:
                    stages = ["Semi-Final", "Final"]
                else:
                    stages = ["Quarter-Final", "Semi-Final", "Final"]

        remaining = list(knockout_teams)
        for stage in stages:
            if len(remaining) < 2:
                break
            next_round = []
            random.shuffle(remaining)
            for i in range(0, len(remaining) - 1, 2):
                home = remaining[i]
                away = remaining[i + 1]
                hs, as_ = _simulate_score(
                    TEAM_STRENGTHS.get(home, 60), TEAM_STRENGTHS.get(away, 60))

                extra_time_flag = False
                penalty_shootout_flag = False
                h_pen = None
                a_pen = None

                et_hs, et_as = 0, 0
                if hs == as_:
                    extra_time_flag = True
                    et_hs = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                    et_as = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                    hs += et_hs
                    as_ += et_as
                    if hs == as_:
                        penalty_shootout_flag = True
                        shootout_events = _simulate_penalty_shootout(match_id, teams[home], teams[away])
                        h_pen = sum(1 for s in shootout_events if s["team"] == "home" and s["scored"])
                        a_pen = sum(1 for s in shootout_events if s["team"] == "away" and s["scored"])
                        for s in shootout_events:
                            all_penalties.append(s)
                        event_hs = hs - et_hs
                        event_as = as_ - et_as
                    else:
                        event_hs, event_as = hs, as_
                else:
                    event_hs, event_as = hs, as_

                pg, pc, ps, pp, ratings, mdet, lu = _generate_match_events(
                    event_hs, event_as, teams[home], teams[away], match_id, (5, 120) if extra_time_flag else (10, 94))
                mdet["extra_time"] = extra_time_flag
                mdet["penalty_shootout"] = penalty_shootout_flag
                mdet["home_penalty_score"] = h_pen
                mdet["away_penalty_score"] = a_pen

                for _, r in pg.iterrows():
                    all_goals_events.append(r.to_dict())
                for _, r in pc.iterrows():
                    all_cards.append(r.to_dict())
                for _, r in ps.iterrows():
                    all_subs.append(r.to_dict())
                for _, r in pp.iterrows():
                    all_penalties.append(r.to_dict())
                for pid, rdat in ratings.items():
                    rdat["match_id"] = match_id
                    rdat["player_id"] = pid
                    rdat["team_id"] = teams[home]["team_id"] if any(p["player_id"] == pid for p in teams[home]["players"]) else teams[away]["team_id"]
                    all_ratings.append(rdat)
                for _, r in lu.iterrows():
                    all_lineups.append(r.to_dict())

                all_formations.append({
                    "match_id": match_id, "team_id": teams[home]["team_id"],
                    "formation": mdet["home_formation"], "tactic": "Standard",
                })
                all_formations.append({
                    "match_id": match_id, "team_id": teams[away]["team_id"],
                    "formation": mdet["away_formation"], "tactic": "Standard",
                })
                mdet["tournament_year"] = year
                mdet["stage"] = stage
                all_match_details.append(mdet)

                all_matches.append({
                    "match_id": match_id, "tournament_year": year,
                    "stage": stage, "home_team": home, "away_team": away,
                    "home_score": hs, "away_score": as_,
                    "home_team_id": teams[home]["team_id"],
                    "away_team_id": teams[away]["team_id"],
                })
                match_id += 1

                if hs > as_ or (penalty_shootout_flag and h_pen > a_pen):
                    winner = home
                else:
                    winner = away
                next_round.append(winner)
            remaining = next_round

    dfs = {
        "matches": pd.DataFrame(all_matches) if all_matches else pd.DataFrame(),
        "lineups": pd.DataFrame(all_lineups) if all_lineups else pd.DataFrame(),
        "goals": pd.DataFrame(all_goals_events) if all_goals_events else pd.DataFrame(),
        "cards": pd.DataFrame(all_cards) if all_cards else pd.DataFrame(),
        "substitutions": pd.DataFrame(all_subs) if all_subs else pd.DataFrame(),
        "penalties": pd.DataFrame(all_penalties) if all_penalties else pd.DataFrame(),
        "ratings": pd.DataFrame(all_ratings) if all_ratings else pd.DataFrame(),
        "formations": pd.DataFrame(all_formations) if all_formations else pd.DataFrame(),
        "match_details": pd.DataFrame(all_match_details) if all_match_details else pd.DataFrame(),
    }

    _save_dataframes(dfs)
    return dfs


def _save_dataframes(dfs: dict):
    out = _get_data_dir()
    for name, df in dfs.items():
        if not df.empty:
            path = out / f"{name}.csv"
            df.to_csv(path, index=False)
            print(f"[SAVE] {name}: {len(df)} rows -> {path}")


if __name__ == "__main__":
    build_worldcup_dataset()
