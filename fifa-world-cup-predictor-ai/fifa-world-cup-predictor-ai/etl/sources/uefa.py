import pandas as pd
import requests
from pathlib import Path
from datetime import datetime
import random

DATA_DIR = Path(__file__).parent.parent / "data"
UEFA_BASE = "https://www.uefa.com"

def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

def _fetch_uefa_matches(competition: str = "cl", season: str = "2024") -> pd.DataFrame:
    try:
        url = f"{UEFA_BASE}/uefachampionsleague/api/v3/competitions/{competition}/seasons/{season}/matches"
        resp = requests.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        resp.raise_for_status()
        data = resp.json()
        matches = []
        for m in data.get("matches", []):
            matches.append({
                "match_id": m.get("id"),
                "season": season,
                "stage": m.get("stageName"),
                "home_team_id": m.get("homeTeam", {}).get("id"),
                "away_team_id": m.get("awayTeam", {}).get("id"),
                "home_score": m.get("homeScore", {}).get("current"),
                "away_score": m.get("awayScore", {}).get("current"),
                "date": m.get("date"),
            })
        return pd.DataFrame(matches)
    except Exception as e:
        print(f"[UEFA] API fetch failed: {e}")
        return pd.DataFrame()

def _generate_synthetic_uefa_data(num_matches: int = 50) -> pd.DataFrame:
    random.seed(42)
    teams = [
        (1, "Real Madrid"), (2, "FC Barcelona"), (3, "Manchester City"),
        (4, "Bayern Munich"), (5, "Paris Saint-Germain"), (6, "AC Milan"),
        (7, "Inter Milan"), (8, "Juventus"), (9, "Liverpool"),
        (10, "Arsenal"), (11, "Chelsea"), (12, "Borussia Dortmund"),
        (13, "Tottenham"), (14, "Atletico Madrid"), (15, "Napoli"),
        (16, "Benfica"), (17, "Porto"), (18, "Ajax"),
    ]
    stages = ["Group Stage", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]

    rows = []
    match_id = 1000
    for _ in range(num_matches):
        home = random.choice(teams)
        away = random.choice([t for t in teams if t != home])
        row = {
            "match_id": match_id,
            "season": "2024",
            "stage": random.choice(stages),
            "home_team_id": home[0],
            "home_team_name": home[1],
            "away_team_id": away[0],
            "away_team_name": away[1],
            "home_score": random.randint(0, 5),
            "away_score": random.randint(0, 5),
            "date": f"2024-{random.randint(9,12):02d}-{random.randint(1,28):02d}",
            "player_id": random.randint(1, 500),
            "team_id": home[0],
            "minutes_played": random.choice([90, 90, 90, 90, 45, 60, 75]),
            "goals": random.choices([0, 0, 0, 0, 0, 1, 2], weights=[40, 30, 15, 5, 5, 4, 1])[0],
            "assists": random.choices([0, 0, 0, 1, 2], weights=[50, 20, 15, 10, 5])[0],
            "shots": random.randint(0, 8),
            "shots_on_target": 0,
            "passes": random.randint(20, 100),
            "pass_accuracy": round(random.uniform(0.6, 0.98), 2),
            "tackles": random.randint(0, 8),
            "fouls": random.randint(0, 5),
            "yellow": random.choices([0, 0, 0, 1], weights=[60, 20, 15, 5])[0],
            "red": random.choices([0, 0, 0, 0, 1], weights=[80, 10, 5, 3, 2])[0],
            "rating": round(random.uniform(5.5, 9.5), 2),
        }
        row["shots_on_target"] = min(row["shots"], random.randint(0, max(1, row["shots"])))
        rows.append(row)
        match_id += 1

    df = pd.DataFrame(rows)
    cache_path = _get_data_dir() / "uefa_synthetic.csv"
    df.to_csv(cache_path, index=False)
    print(f"[UEFA] Generated {len(df)} synthetic match records")
    return df

def fetch_uefa_data() -> pd.DataFrame:
    cache_path = _get_data_dir() / "uefa_synthetic.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"[UEFA] Loaded {len(df)} records from local cache")
        return df

    df = _fetch_uefa_matches()
    if df.empty:
        df = _generate_synthetic_uefa_data(50)
    return df
