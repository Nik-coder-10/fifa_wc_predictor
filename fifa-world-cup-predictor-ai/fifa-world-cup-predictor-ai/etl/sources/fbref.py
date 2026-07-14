import pandas as pd
import requests
from pathlib import Path
from bs4 import BeautifulSoup
import random

DATA_DIR = Path(__file__).parent.parent / "data"
FBREF_BASE = "https://fbref.com"

def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

def _scrape_fbref_league(league_url: str) -> pd.DataFrame:
    try:
        resp = requests.get(league_url, timeout=20, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        table = soup.find("table", {"id": "stats_standard"})
        if not table:
            return pd.DataFrame()
        df = pd.read_html(str(table))[0]
        df.columns = ["_".join(col).strip() for col in df.columns]
        return df
    except Exception as e:
        print(f"[FBREF] Scrape failed: {e}")
        return pd.DataFrame()

def _generate_synthetic_fbref_data(num_players: int = 300) -> pd.DataFrame:
    random.seed(42)
    positions = ["FW", "MF", "DF", "GK"]
    rows = []
    for pid in range(1, num_players + 1):
        pos = random.choice(positions)
        mins = random.randint(0, 3000)
        g90 = round(random.uniform(0, 1.5), 2) if pos in ["FW", "MF"] else round(random.uniform(0, 0.2), 2)
        a90 = round(random.uniform(0, 1.0), 2) if pos in ["FW", "MF"] else round(random.uniform(0, 0.3), 2)
        rows.append({
            "player_id": pid,
            "player_name": f"Player_{pid}",
            "match_id": random.randint(1, 500) if random.random() > 0.3 else pd.NA,
            "minutes_played": mins,
            "goals_per90": g90,
            "assists_per90": a90,
            "xg": round(g90 * mins / 90, 2),
            "xg_assist": round(a90 * mins / 90, 2),
            "progressive_carries": random.randint(0, 150),
            "progressive_passes": random.randint(0, 200),
            "pressures": random.randint(0, 200),
            "pressures_successful": 0,
            "defensive_actions": random.randint(0, 150),
            "interceptions": random.randint(0, 80),
            "tackles_won": random.randint(0, 100),
            "aerial_duels_won": random.randint(0, 80),
            "fouls_committed": random.randint(0, 60),
            "fouls_drawn": random.randint(0, 80),
            "cards_yellow": random.randint(0, 10),
            "cards_red": random.randint(0, 2),
        })
    df = pd.DataFrame(rows)
    cache_path = _get_data_dir() / "fbref_synthetic.csv"
    df.to_csv(cache_path, index=False)
    print(f"[FBREF] Generated {len(df)} synthetic player records")
    return df

def fetch_fbref_data() -> pd.DataFrame:
    cache_path = _get_data_dir() / "fbref_synthetic.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"[FBREF] Loaded {len(df)} records from local cache")
        return df

    df = _scrape_fbref_league(f"{FBREF_BASE}/en/comps/9/Premier-League-Stats")
    if df.empty:
        df = _generate_synthetic_fbref_data(300)
    return df
