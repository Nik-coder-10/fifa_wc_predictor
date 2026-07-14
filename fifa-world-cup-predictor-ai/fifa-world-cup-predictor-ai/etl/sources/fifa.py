import pandas as pd
import requests
import json
from pathlib import Path
from datetime import datetime, timedelta
import random

FIFA_RANKING_API = "https://api.fifa.com/api/v3/ranking/men"
FIFA_WORLDCUP_API = "https://api.fifa.com/api/v3/tournaments"

DATA_DIR = Path(__file__).parent.parent / "data"

def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

def _fetch_fifa_ranking() -> pd.DataFrame:
    try:
        resp = requests.get(FIFA_RANKING_API, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        resp.raise_for_status()
        data = resp.json()
        rows = []
        for entry in data.get("results", []):
            rows.append({
                "country_id": entry.get("idCountry"),
                "country_name": entry.get("name"),
                "country_code": entry.get("code"),
                "rank_position": entry.get("rank"),
                "rank_points": entry.get("points"),
                "rank_date": data.get("lastUpdated", datetime.now().isoformat())
            })
        df = pd.DataFrame(rows)
        df_path = _get_data_dir() / "fifa_ranking.csv"
        df.to_csv(df_path, index=False)
        return df
    except Exception as e:
        print(f"[FIFA] API fetch failed: {e}")
        return pd.DataFrame()

def _generate_synthetic_fifa_data(num_players: int = 200) -> pd.DataFrame:
    random.seed(42)
    nations = [
        ("BRA", "Brazil"), ("GER", "Germany"), ("ARG", "Argentina"),
        ("FRA", "France"), ("ESP", "Spain"), ("ENG", "England"),
        ("NED", "Netherlands"), ("POR", "Portugal"), ("ITA", "Italy"),
        ("URU", "Uruguay"), ("BEL", "Belgium"), ("CRO", "Croatia"),
    ]
    positions = ["GK", "DEF", "MID", "FWD"]
    first_names = ["Lucas", "Gabriel", "Mateo", "Rafael", "Diego", "Thiago",
                   "Hans", "Karl", "Lukas", "Max", "Felix", "Leon"]
    last_names = ["Silva", "Santos", "Oliveira", "Rodriguez", "Martinez",
                  "Garcia", "Muller", "Schmidt", "Wagner", "Becker"]

    rows = []
    for pid in range(1, num_players + 1):
        nation = random.choice(nations)
        rows.append({
            "player_id": pid,
            "player_name": f"{random.choice(first_names)} {random.choice(last_names)}",
            "birth_date": f"{random.randint(1985, 2005)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "height_cm": random.randint(165, 200),
            "weight_kg": random.randint(60, 95),
            "position": random.choice(positions),
            "foot": random.choice(["Left", "Right", "Both"]),
            "club_id": random.randint(1, 50),
            "country_id": nation[0],
            "country_name": nation[1],
            "appearances": random.randint(0, 150),
            "goals": random.randint(0, 60),
            "assists": random.randint(0, 40),
            "yellow_cards": random.randint(0, 30),
            "red_cards": random.randint(0, 5),
            "minutes_played": random.randint(0, 12000),
            "passes_completed": random.randint(0, 8000),
            "passes_attempted": 0,
            "tackles": random.randint(0, 300),
            "interceptions": random.randint(0, 200),
            "shots_on_target": random.randint(0, 150),
            "shots_off_target": random.randint(0, 200),
            "dribbles": random.randint(0, 400),
            "fouls_committed": random.randint(0, 200),
            "fouls_suffered": random.randint(0, 250),
            "rating": round(random.uniform(5.0, 9.5), 2),
        })
    df = pd.DataFrame(rows)
    cache_path = _get_data_dir() / "fifa_synthetic.csv"
    df.to_csv(cache_path, index=False)
    print(f"[FIFA] Generated {num_players} synthetic player records")
    return df

def _generate_synthetic_fifa_ranking() -> pd.DataFrame:
    nations = [
        "Argentina", "France", "Brazil", "England", "Belgium",
        "Portugal", "Netherlands", "Spain", "Germany", "Croatia",
        "Italy", "Uruguay", "Morocco", "USA", "Colombia"
    ]
    rows = []
    for rank, name in enumerate(nations, 1):
        rows.append({
            "rank_position": rank,
            "country_name": name,
            "rank_points": round(1900 - (rank * 15) + random.uniform(-5, 5), 2),
            "rank_date": datetime.now().strftime("%Y-%m-%d")
        })
    return pd.DataFrame(rows)

def fetch_fifa_data() -> pd.DataFrame:
    cache_path = _get_data_dir() / "fifa_synthetic.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"[FIFA] Loaded {len(df)} records from local cache")
        return df

    df_ranking = _fetch_fifa_ranking()
    if not df_ranking.empty:
        df_ranking.to_csv(_get_data_dir() / "fifa_ranking.csv", index=False)

    df = _generate_synthetic_fifa_data(200)
    ranking = _generate_synthetic_fifa_ranking()
    ranking.to_csv(_get_data_dir() / "fifa_ranking_synthetic.csv", index=False)
    return df

def _read_local_csv(filename: str) -> pd.DataFrame:
    path = _get_data_dir() / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()
