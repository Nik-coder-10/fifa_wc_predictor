"""
2026 FIFA World Cup Tournament Simulator.
Generates full tournament: groups, knockouts, lineups, subs, cards, ratings, scores, ET, pens.
"""
import pandas as pd
import numpy as np
import random, json
from pathlib import Path
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup" / "2026"
random.seed(2026)
np.random.seed(2026)

# ── 48 teams qualified for 2026 (hosts: USA, Canada, Mexico) ──
TEAMS_2026 = [
    # Hosts
    "USA", "Canada", "Mexico",
    # UEFA (16)
    "France", "Spain", "England", "Argentina", "Brazil", "Germany", "Netherlands",
    "Portugal", "Belgium", "Italy", "Croatia", "Denmark", "Switzerland", "Austria",
    "Norway", "Ukraine",
    # CONMEBOL (6)
    "Colombia", "Uruguay", "Ecuador", "Peru", "Chile", "Paraguay",
    # CAF (9)
    "Morocco", "Senegal", "Nigeria", "Egypt", "Ghana", "Cameroon", "Ivory Coast",
    "Tunisia", "Algeria",
    # AFC (8)
    "Japan", "South Korea", "Iran", "Saudi Arabia", "Australia", "Qatar",
    "Iraq", "Uzbekistan",
    # CONCACAF (3 + 3 hosts)
    "Costa Rica", "Panama", "Jamaica",
]

GROUPS = {
    "A": ["Canada", "Germany", "Saudi Arabia", "Cameroon"],
    "B": ["USA", "England", "Iran", "Senegal"],
    "C": ["Mexico", "France", "Japan", "Nigeria"],
    "D": ["Brazil", "Spain", "South Korea", "Tunisia"],
    "E": ["Argentina", "Netherlands", "Australia", "Ghana"],
    "F": ["Portugal", "Croatia", "Morocco", "Jamaica"],
    "G": ["Belgium", "Uruguay", "Iraq", "Algeria"],
    "H": ["Italy", "Colombia", "Qatar", "Ivory Coast"],
    "I": ["Denmark", "Switzerland", "Egypt", "Panama"],
    "J": ["Austria", "Norway", "Paraguay", "Costa Rica"],
    "K": ["Ukraine", "Ecuador", "Chile", "Uzbekistan"],
    "L": ["Peru", "Senegal_dup", "India", "Cape_Verde"],
}

# Fix group L — use real teams
GROUPS["L"] = ["Peru", "Serbia", "Poland", "Scotland"]

# Strength from metadata
from worldcup.metadata import TEAM_STRENGTHS
TEAM_STRENGTHS_2026 = {t: TEAM_STRENGTHS.get(t, 60) for t in TEAMS_2026}
# Add missing teams
for t in ["Poland", "Scotland", "Serbia"]:
    TEAM_STRENGTHS_2026[t] = TEAM_STRENGTHS.get(t, 65)

SQUAD_POSITIONS = ["GK", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID",
                   "FWD", "FWD", "FWD", "GK", "DEF", "DEF", "MID", "MID", "FWD",
                   "FWD", "DEF", "MID", "GK", "FWD"]
STAGES_ORDER = ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]

def _code(name):
    from worldcup.metadata import NATION_FIFA_CODES
    return NATION_FIFA_CODES.get(name, name[:3].upper())

def _generate_squad(nation, year, team_id, player_id_offset):
    from worldcup.metadata import NATION_PLAYER_NAMES
    names = NATION_PLAYER_NAMES.get(nation, [f"{nation}_{i}" for i in range(23)])
    code = _code(nation)
    players = []
    for i in range(23):
        name = names[i] if i < len(names) else f"{nation} Player {i+1}"
        players.append({
            "player_id": player_id_offset + i,
            "player_name": name,
            "nation": nation,
            "code": code,
            "position": SQUAD_POSITIONS[i],
            "jersey": i + 1,
            "is_goalkeeper": SQUAD_POSITIONS[i] == "GK",
        })
    return {
        "team_id": team_id,
        "nation": nation,
        "code": code,
        "strength": TEAM_STRENGTHS_2026.get(nation, 60),
        "players": players,
    }

def _simulate_score(home_strength, away_strength):
    diff = home_strength - away_strength
    hg = max(0, int(np.random.poisson(max(0.3, 1.2 + diff * 0.04))))
    ag = max(0, int(np.random.poisson(max(0.3, 1.2 - diff * 0.04))))
    return hg, ag

def _generate_match_events(home_score, away_score, home_team, away_team, match_id, minute_range=(1, 95)):
    from worldcup.builder import _generate_match_events as _bme
    return _bme(home_score, away_score, home_team, away_team, match_id, minute_range)

def _simulate_penalty_shootout(match_id, home_team, away_team):
    from worldcup.builder import _simulate_penalty_shootout as _sps
    return _sps(match_id, home_team, away_team)


class WorldCupSimulator:
    """Full 2026 World Cup tournament simulator."""

    def __init__(self, year=2026):
        self.year = year
        self.match_id = 1
        self.groups = GROUPS
        self.data = {
            "matches": [], "lineups": [], "goals": [], "cards": [],
            "substitutions": [], "penalties": [], "ratings": [],
            "formations": [], "match_details": [],
        }
        self.teams = {}
        self._build_teams()

    def _build_teams(self):
        year = self.year
        all_nations = list(dict.fromkeys(
            n for grp in self.groups.values() for n in grp))
        for idx, nation in enumerate(all_nations):
            team_id = idx + 1
            self.teams[nation] = _generate_squad(
                nation, year, team_id, idx * 23 + 1000)

    def _record_match(self, home, away, hs, as_, stage, mdet, pg, pc, ps, pp, ratings, lu):
        mid = self.match_id
        for _, r in pg.iterrows():
            self.data["goals"].append(r.to_dict())
        for _, r in pc.iterrows():
            self.data["cards"].append(r.to_dict())
        for _, r in ps.iterrows():
            self.data["substitutions"].append(r.to_dict())
        for _, r in pp.iterrows():
            self.data["penalties"].append(r.to_dict())
        for pid, rdat in ratings.items():
            rdat["match_id"] = mid
            rdat["player_id"] = pid
            tid = self.teams[home]["team_id"] if any(
                p["player_id"] == pid for p in self.teams[home]["players"]
            ) else self.teams[away]["team_id"]
            rdat["team_id"] = tid
            self.data["ratings"].append(rdat)
        for _, r in lu.iterrows():
            self.data["lineups"].append(r.to_dict())
        self.data["formations"].append({
            "match_id": mid, "team_id": self.teams[home]["team_id"],
            "formation": mdet["home_formation"], "tactic": "Standard",
        })
        self.data["formations"].append({
            "match_id": mid, "team_id": self.teams[away]["team_id"],
            "formation": mdet["away_formation"], "tactic": "Standard",
        })
        mdet["tournament_year"] = self.year
        mdet["stage"] = stage
        self.data["match_details"].append(mdet)
        self.data["matches"].append({
            "match_id": mid, "tournament_year": self.year,
            "stage": stage, "home_team": home, "away_team": away,
            "home_score": hs, "away_score": as_,
            "home_team_id": self.teams[home]["team_id"],
            "away_team_id": self.teams[away]["team_id"],
        })
        self.match_id += 1

    def simulate_group_stage(self):
        """Simulate all group matches."""
        print("  Group Stage...")
        standings = {n: {"pts": 0, "gd": 0, "gf": 0, "ga": 0, "w":0,"d":0,"l":0}
                     for grp in self.groups.values() for n in grp}

        for gname, gteams in self.groups.items():
            for i in range(len(gteams)):
                for j in range(i + 1, len(gteams)):
                    home, away = gteams[i], gteams[j]
                    hs, as_ = _simulate_score(
                        TEAM_STRENGTHS_2026.get(home, 60),
                        TEAM_STRENGTHS_2026.get(away, 60))
                    pg, pc, ps, pp, ratings, mdet, lu = _generate_match_events(
                        hs, as_, self.teams[home], self.teams[away],
                        self.match_id, (10, 94))
                    self._record_match(home, away, hs, as_, "Group Stage",
                                       mdet, pg, pc, ps, pp, ratings, lu)

                    standings[home]["gf"] += hs
                    standings[home]["ga"] += as_
                    standings[away]["gf"] += as_
                    standings[away]["ga"] += hs
                    if hs > as_:
                        standings[home]["pts"] += 3; standings[home]["w"] += 1
                        standings[away]["l"] += 1
                    elif as_ > hs:
                        standings[away]["pts"] += 3; standings[away]["w"] += 1
                        standings[home]["l"] += 1
                    else:
                        standings[home]["pts"] += 1; standings[home]["d"] += 1
                        standings[away]["pts"] += 1; standings[away]["d"] += 1

        # Print group standings
        for gname, gteams in self.groups.items():
            s = sorted(gteams, key=lambda n: (standings[n]["pts"],
                       standings[n]["gf"] - standings[n]["ga"]), reverse=True)
            print(f"    Group {gname}:")
            for rank, n in enumerate(s, 1):
                st = standings[n]
                print(f"      {rank}. {n}: {st['pts']}pts ({st['w']}-{st['d']}-{st['l']}, "
                      f"{st['gf']}-{st['ga']}, GD {st['gf']-st['ga']})")

        # Top 2 per group + 8 best third-placed
        group_winners = []
        group_runners = []
        group_thirds = []
        for gname, gteams in self.groups.items():
            s = sorted(gteams, key=lambda n: (standings[n]["pts"],
                       standings[n]["gf"] - standings[n]["ga"]), reverse=True)
            group_winners.append(s[0])
            group_runners.append(s[1])
            group_thirds.append(s[2])

        # Sort third-placed teams across all groups
        group_thirds_sorted = sorted(group_thirds,
            key=lambda n: (standings[n]["pts"],
                           standings[n]["gf"] - standings[n]["ga"]), reverse=True)
        best_thirds = group_thirds_sorted[:8]
        third_out = group_thirds_sorted[8:]

        print(f"\n    Group winners: {', '.join(group_winners)}")
        print(f"    Runners-up: {', '.join(group_runners)}")
        print(f"    Best 3rd-placed: {', '.join(best_thirds)}")
        print(f"    Eliminated 3rd: {', '.join(third_out)}")

        self.knockout_teams = group_winners + group_runners + best_thirds
        self.standings = standings
        return self.knockout_teams

    def simulate_knockout(self):
        """Simulate Round of 32 through Final."""
        # R32 pairing: group winners vs best 3rd, runners vs runners
        # Simplified pairing: seed 1-8 play 3rd-placed, rest pair as bracket
        remaining = list(self.knockout_teams)
        random.shuffle(remaining)

        stages = ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]
        stage_map = {s: i for i, s in enumerate(stages)}

        for stage in stages:
            if len(remaining) < 2:
                break
            n_matches = len(remaining) // 2
            next_round = []
            print(f"\n  {stage} ({len(remaining)} teams, {n_matches} matches):")

            for i in range(n_matches):
                home = remaining[i]
                away = remaining[len(remaining) - 1 - i]
                hs, as_ = _simulate_score(
                    TEAM_STRENGTHS_2026.get(home, 60),
                    TEAM_STRENGTHS_2026.get(away, 60))

                extra_time_flag = False
                penalty_shootout_flag = False
                h_pen = None
                a_pen = None
                event_hs, event_as = hs, as_

                # Handle draws in knockout
                if hs == as_:
                    extra_time_flag = True
                    et_hs = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                    et_as = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                    hs += et_hs
                    as_ += et_as
                    if hs == as_:
                        penalty_shootout_flag = True
                        shootout_events = _simulate_penalty_shootout(
                            self.match_id, self.teams[home], self.teams[away])
                        h_pen = sum(1 for s in shootout_events
                                    if s["team"] == "home" and s["scored"])
                        a_pen = sum(1 for s in shootout_events
                                    if s["team"] == "away" and s["scored"])
                        for s in shootout_events:
                            self.data["penalties"].append(s)
                        event_hs, event_as = hs - et_hs, as_ - et_as
                    else:
                        event_hs, event_as = hs, as_

                mrange = (5, 120) if extra_time_flag else (10, 94)
                pg, pc, ps, pp, ratings, mdet, lu = _generate_match_events(
                    event_hs, event_as, self.teams[home], self.teams[away],
                    self.match_id, mrange)
                mdet["extra_time"] = extra_time_flag
                mdet["penalty_shootout"] = penalty_shootout_flag
                mdet["home_penalty_score"] = h_pen
                mdet["away_penalty_score"] = a_pen

                self._record_match(home, away, hs, as_, stage,
                                   mdet, pg, pc, ps, pp, ratings, lu)

                # Determine winner
                if hs > as_:
                    winner = home
                elif as_ > hs:
                    winner = away
                elif penalty_shootout_flag:
                    winner = home if h_pen > a_pen else away
                else:
                    winner = random.choice([home, away])

                et_str = " (ET)" if extra_time_flag else ""
                pen_str = f" ({h_pen}-{a_pen} pens)" if penalty_shootout_flag else ""
                print(f"    {home} {hs}-{as_} {away}{et_str}{pen_str} -> {winner}")
                next_round.append(winner)

            remaining = next_round

        # Third Place — losers from SF
        sf_losers = []
        for m in self.data["matches"]:
            if m["stage"] == "Semi-Final":
                md = [d for d in self.data["match_details"] if d["match_id"] == m["match_id"]]
                went_to_pens = md and md[0].get("penalty_shootout", False)
                if m["home_score"] > m["away_score"]:
                    sf_losers.append(m["away_team"])
                elif m["away_score"] > m["home_score"]:
                    sf_losers.append(m["home_team"])
                elif went_to_pens and md:
                    h_pen = md[0].get("home_penalty_score", 0) or 0
                    a_pen = md[0].get("away_penalty_score", 0) or 0
                    if h_pen > a_pen:
                        sf_losers.append(m["away_team"])
                    else:
                        sf_losers.append(m["home_team"])
        if len(sf_losers) >= 2:
            a, b = sf_losers[0], sf_losers[1]
            hs_90, as_90 = _simulate_score(TEAM_STRENGTHS_2026.get(a, 60), TEAM_STRENGTHS_2026.get(b, 60))
            et_needed = hs_90 == as_90
            if et_needed:
                et_hs = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                et_as = random.choices([0, 1, 0], weights=[3, 1, 3])[0]
                hs, as_ = hs_90 + et_hs, as_90 + et_as
            else:
                hs, as_ = hs_90, as_90
            pg, pc, ps, pp, ratings, mdet, lu = _generate_match_events(
                hs_90, as_90, self.teams[a], self.teams[b],
                self.match_id, (5, 120) if et_needed else (10, 94))
            mdet["extra_time"] = et_needed
            mdet["penalty_shootout"] = False
            self._record_match(a, b, hs, as_, "Third Place",
                               mdet, pg, pc, ps, pp, ratings, lu)
            et_str = " (ET)" if et_needed else ""
            print(f"\n  Third Place: {a} {hs}-{as_} {b}{et_str}")

        # Print final result
        final_matches = [m for m in self.data["matches"] if m["stage"] == "Final"]
        if final_matches:
            fm = final_matches[0]
            print(f"\n{'='*50}")
            print(f"  WORLD CUP {self.year} CHAMPION: {fm['home_team'] if fm['home_score'] > fm['away_score'] else fm['away_team']}")
            print(f"  {fm['home_team']} {fm['home_score']}-{fm['away_score']} {fm['away_team']}")
            print(f"{'='*50}")

    def run(self):
        """Run full tournament simulation."""
        print(f"=== 2026 FIFA WORLD CUP SIMULATION ===\n")
        self.simulate_group_stage()
        self.simulate_knockout()
        self.export_csv()
        return self.data

    def export_csv(self, out_dir=None):
        """Save all data to CSV files."""
        out = Path(out_dir) if out_dir else DATA_DIR
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in self.data.items():
            if rows:
                df = pd.DataFrame(rows)
                path = out / f"{name}.csv"
                df.to_csv(path, index=False)
                print(f"  [SAVE] {name}: {len(df)} rows -> {path}")

    def validate(self):
        """Validate tournament structure."""
        checks = []
        def check(cond, msg):
            checks.append((cond, msg))
            return cond

        matches_df = pd.DataFrame(self.data["matches"])
        n_matches = len(matches_df)

        check(n_matches > 0, "Matches generated")
        check(len(matches_df[matches_df["stage"] == "Group Stage"]) == 72,
              "72 group stage matches (12 groups x 6 matches)")

        for stage in ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]:
            cnt = len(matches_df[matches_df["stage"] == stage])
            if stage == "Round of 32": check(cnt == 16, f"16 {stage} matches (got {cnt})")
            elif stage == "Round of 16": check(cnt == 8, f"8 {stage} matches (got {cnt})")
            elif stage == "Quarter-Final": check(cnt == 4, f"4 {stage} matches (got {cnt})")
            elif stage == "Semi-Final": check(cnt == 2, f"2 {stage} matches (got {cnt})")
            elif stage == "Final": check(cnt == 1, f"1 {stage} match (got {cnt})")

        third = len(matches_df[matches_df["stage"] == "Third Place"])
        check(third <= 1, "Third Place <= 1 match")

        total_expected = 72 + 16 + 8 + 4 + 2 + 1 + third
        check(n_matches == total_expected, f"Total matches: {n_matches} (expected ~{total_expected})")

        # Check all match IDs unique
        check(matches_df["match_id"].is_unique, "All match_id unique")

        # Check data completeness (goals/cards may be absent for 0-0 or cardless matches)
        for key, required in [("lineups", True), ("goals", False), ("cards", False),
                              ("substitutions", True), ("ratings", True), ("formations", True),
                              ("match_details", True)]:
            df = pd.DataFrame(self.data[key])
            check(len(df) > 0, f"{key}: {len(df)} rows")
            coverage = df["match_id"].nunique()
            missing = n_matches - coverage
            if required:
                check(coverage == n_matches,
                      f"{key}: covers all {n_matches} matches (got {coverage}, missing {missing})")
            else:
                check(coverage >= n_matches * 0.9,
                      f"{key}: covers >=90% of {n_matches} matches (got {coverage}, missing {missing})")

        # Check knockout progression
        for stage in ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final"]:
            cnt = len(matches_df[matches_df["stage"] == stage])
            next_cnt = len(matches_df[matches_df["stage"] == STAGES_ORDER[STAGES_ORDER.index(stage) + 1]])
            if cnt > 0 and next_cnt > 0:
                check(cnt == next_cnt * 2, f"{stage} ({cnt}) -> next ({next_cnt}) halves correctly")

        print(f"\n=== VALIDATION ({sum(1 for c in checks if c[0])}/{len(checks)} passed) ===")
        for ok, msg in checks:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {msg}")
        return all(ok for ok, _ in checks)


if __name__ == "__main__":
    sim = WorldCupSimulator()
    sim.run()
    sim.validate()
