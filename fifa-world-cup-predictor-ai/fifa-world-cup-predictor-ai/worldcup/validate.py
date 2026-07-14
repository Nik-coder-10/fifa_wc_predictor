"""
Validation and summary statistics for the World Cup dataset.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from .metadata import ALL_WORLD_CUPS, TEAM_STRENGTHS

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"


def load_all_data() -> dict:
    out = {}
    for name in ["matches", "lineups", "goals", "cards", "substitutions",
                  "penalties", "ratings", "formations", "match_details"]:
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path)
    return out


def validate_tournament_integrity(dfs: dict) -> list:
    matches = dfs.get("matches", pd.DataFrame())
    results = []

    for tourn in ALL_WORLD_CUPS:
        year = tourn["year"]
        tourn_matches = matches[matches["tournament_year"] == year]
        n_matches = len(tourn_matches)
        expected = tourn["matches"]

        errors = []
        if n_matches < expected * 0.7:
            errors.append(f"Only {n_matches} matches generated (expected ~{expected})")
        if tourn_matches.empty:
            errors.append("No matches generated")

        final_matches = tourn_matches[tourn_matches["stage"] == "Final"]
        winner = tourn["winner"]

        results.append({
            "year": year,
            "host": tourn["host"],
            "winner": winner,
            "runner_up": tourn["runner_up"],
            "matches_generated": n_matches,
            "matches_expected": expected,
            "errors": errors,
            "valid": len(errors) == 0,
        })
    return results


def compute_row_counts(dfs: dict) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        rows.append({
            "table": name,
            "row_count": len(df),
            "column_count": len(df.columns) if not df.empty else 0,
        })
    return pd.DataFrame(rows)


def compute_summary_statistics(dfs: dict) -> dict:
    matches = dfs.get("matches", pd.DataFrame())
    ratings = dfs.get("ratings", pd.DataFrame())
    cards = dfs.get("cards", pd.DataFrame())
    penalties = dfs.get("penalties", pd.DataFrame())
    goals = dfs.get("goals", pd.DataFrame())
    subs = dfs.get("substitutions", pd.DataFrame())
    lineups = dfs.get("lineups", pd.DataFrame())
    formations = dfs.get("formations", pd.DataFrame())

    stats = {
        "total_matches": len(matches),
        "total_tournaments": matches["tournament_year"].nunique() if not matches.empty else 0,
        "total_teams_participated": len(set(
            list(matches["home_team"].unique()) + list(matches["away_team"].unique())
        )) if not matches.empty else 0,
        "total_goals_scored": int(matches["home_score"].sum() + matches["away_score"].sum()) if not matches.empty else 0,
        "total_players": ratings["player_id"].nunique() if not ratings.empty else 0,
        "total_lineup_entries": len(lineups),
        "total_goal_events": len(goals),
        "total_card_events": len(cards),
        "total_cards": len(cards),
        "total_substitutions": len(subs),
        "total_penalty_events": len(penalties),
        "total_formations": len(formations),
        "total_player_ratings": len(ratings),
    }

    if not matches.empty:
        stats["avg_goals_per_match"] = round(
            (matches["home_score"].sum() + matches["away_score"].sum()) / len(matches), 2)
        stats["avg_home_score"] = round(matches["home_score"].mean(), 2)
        stats["avg_away_score"] = round(matches["away_score"].mean(), 2)
        stats["home_win_pct"] = round((matches["home_score"] > matches["away_score"]).mean() * 100, 1)
        stats["away_win_pct"] = round((matches["home_score"] < matches["away_score"]).mean() * 100, 1)
        stats["draw_pct"] = round((matches["home_score"] == matches["away_score"]).mean() * 100, 1)
        stats["highest_scoring_match"] = int(
            (matches["home_score"] + matches["away_score"]).max())
        stats["tournaments"] = sorted(matches["tournament_year"].unique().tolist())

    if not ratings.empty:
        stats["avg_player_rating"] = round(ratings["rating"].mean(), 2)
        stats["max_player_rating"] = round(ratings["rating"].max(), 2)
        stats["min_player_rating"] = round(ratings["rating"].min(), 2)

    return stats


def generate_validation_report(output_dir: str = None) -> dict:
    print("[VALIDATE] Loading data...")
    dfs = load_all_data()

    print("[VALIDATE] Checking tournament integrity...")
    integrity = validate_tournament_integrity(dfs)
    valid_count = sum(1 for r in integrity if r["valid"])
    invalid_count = sum(1 for r in integrity if not r["valid"])

    print("[VALIDATE] Computing row counts...")
    row_counts = compute_row_counts(dfs)

    print("[VALIDATE] Computing summary statistics...")
    summary = compute_summary_statistics(dfs)

    report = {
        "report_time": datetime.now().isoformat(),
        "tournament_integrity": {
            "valid_tournaments": valid_count,
            "invalid_tournaments": invalid_count,
            "details": integrity,
        },
        "row_counts": row_counts.to_dict(orient="records") if not row_counts.empty else [],
        "summary_statistics": summary,
        "summary": {
            "total_tournaments": len(ALL_WORLD_CUPS),
            "valid_tournaments": valid_count,
            "invalid_tournaments": invalid_count,
            "overall": "PASS" if invalid_count == 0 else "PARTIAL",
        }
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        import json
        filepath = out_path / f"worldcup_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[VALIDATE] Report written to {filepath}")

    return report


def print_validation_summary(report: dict):
    summary = report.get("summary", {})
    print("=" * 70)
    print("  WORLD CUP DATASET VALIDATION REPORT")
    print("=" * 70)
    print(f"  Total tournaments:    {summary.get('total_tournaments', 0)}")
    print(f"  Valid tournaments:    {summary.get('valid_tournaments', 0)}")
    print(f"  Issues found:         {summary.get('invalid_tournaments', 0)}")
    status = summary.get("overall", "UNKNOWN")
    status_str = f"\033[92m{status}\033[0m" if status == "PASS" else f"\033[93m{status}\033[0m"
    print(f"  Overall:              {status_str}")
    print("=" * 70)

    stats = report.get("summary_statistics", {})
    print(f"\n  Summary Statistics:")
    print(f"  Matches:              {stats.get('total_matches', 0)}")
    print(f"  Goals scored:         {stats.get('total_goals_scored', 0)}")
    print(f"  Avg goals/match:      {stats.get('avg_goals_per_match', 0)}")
    print(f"  Avg home score:       {stats.get('avg_home_score', 0)}")
    print(f"  Avg away score:       {stats.get('avg_away_score', 0)}")
    print(f"  Home win %:           {stats.get('home_win_pct', 0)}%")
    print(f"  Draw %:               {stats.get('draw_pct', 0)}%")
    print(f"  Away win %:           {stats.get('away_win_pct', 0)}%")
    print(f"  Players rated:        {stats.get('total_players', 0)}")
    print(f"  Avg rating:           {stats.get('avg_player_rating', 0)}")
    print(f"  Cards issued:         {stats.get('total_cards', 0)}")
    print(f"  Substitutions:        {stats.get('total_substitutions', 0)}")
    print(f"  Penalties:            {stats.get('total_penalty_events', 0)}")
    print(f"  Formations tracked:   {stats.get('total_formations', 0)}")

    print(f"\n  Row Counts:")
    for row in report.get("row_counts", []):
        print(f"  - {row['table']:20s}: {row['row_count']:>6d} rows ({row['column_count']} cols)")

    print(f"\n  Tournament Integrity Issues:")
    for t in report.get("tournament_integrity", {}).get("details", []):
        if t.get("errors"):
            print(f"  [{t['year']}] {t['winner']} ERRORS: {'; '.join(t['errors'])}")
    print()


if __name__ == "__main__":
    report = generate_validation_report(output_dir=str(DATA_DIR.parent.parent / "reports"))
    print_validation_summary(report)
