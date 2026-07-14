import pandas as pd
import requests
from pathlib import Path
import random

DATA_DIR = Path(__file__).parent.parent / "data"
UNDERSTAT_API = "https://understat.com"

def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

def _fetch_understat_league(league: str = "EPL", season: int = 2024) -> pd.DataFrame:
    try:
        url = f"{UNDERSTAT_API}/league/{league}/{season}"
        resp = requests.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        if tables:
            return tables[0]
        return pd.DataFrame()
    except Exception as e:
        print(f"[UNDERSTAT] API fetch failed: {e}")
        return pd.DataFrame()

def _generate_synthetic_understat_data(num_players: int = 250) -> pd.DataFrame:
    random.seed(42)
    rows = []
    for pid in range(1, num_players + 1):
        xg = round(random.uniform(0, 25), 2)
        xa = round(random.uniform(0, 15), 2)
        rows.append({
            "player_id": pid,
            "player_name": f"Player_{pid}",
            "match_id": random.randint(1, 500) if random.random() > 0.4 else pd.NA,
            "team_id": random.randint(1, 50),
            "team_name": f"Team_{random.randint(1, 50)}",
            "xG": xg,
            "xA": xa,
            "deep": random.randint(0, 100),
            "ppda": round(random.uniform(5, 20), 2),
            "fld": round(random.uniform(0, 5), 2),
            "faw": round(random.uniform(0, 5), 2),
            "sh": random.randint(0, 80),
            "shots_on_target": random.randint(0, 40),
            "xGChain": round(xg * random.uniform(0.8, 1.5), 2),
            "xGBuildup": round(xg * random.uniform(0.3, 0.8), 2),
        })
    df = pd.DataFrame(rows)
    cache_path = _get_data_dir() / "understat_synthetic.csv"
    df.to_csv(cache_path, index=False)
    print(f"[UNDERSTAT] Generated {len(df)} synthetic player records")
    return df

def fetch_understat_data() -> pd.DataFrame:
    cache_path = _get_data_dir() / "understat_synthetic.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"[UNDERSTAT] Loaded {len(df)} records from local cache")
        return df

    df = _fetch_understat_league("EPL", 2024)
    if df.empty:
        df = _generate_synthetic_understat_data(250)
    return df
