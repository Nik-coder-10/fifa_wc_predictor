import pandas as pd
import requests
from pathlib import Path
from datetime import datetime, timedelta
import random

DATA_DIR = Path(__file__).parent.parent / "data"
TM_BASE = "https://www.transfermarkt.com"

def _get_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

def _generate_synthetic_transfers(num_transfers: int = 150) -> pd.DataFrame:
    random.seed(42)
    clubs = [
        (1, "Real Madrid"), (2, "FC Barcelona"), (3, "Manchester City"),
        (4, "Bayern Munich"), (5, "Paris Saint-Germain"), (6, "Liverpool"),
        (7, "Chelsea"), (8, "Manchester United"), (9, "Arsenal"),
        (10, "Juventus"), (11, "AC Milan"), (12, "Inter Milan"),
        (13, "Borussia Dortmund"), (14, "Atletico Madrid"), (15, "Napoli"),
    ]
    types = ["permanent", "loan", "free_transfer", "youth_promotion"]
    type_weights = [0.55, 0.25, 0.15, 0.05]

    rows = []
    for tid in range(1, num_transfers + 1):
        from_club = random.choice(clubs)
        to_club = random.choice([c for c in clubs if c != from_club])
        transfer_type = random.choices(types, weights=type_weights)[0]

        if transfer_type == "free_transfer":
            fee = 0
        elif transfer_type == "loan":
            fee = round(random.uniform(0, 5_000_000), 2)
        elif transfer_type == "youth_promotion":
            fee = 0
        else:
            fee = round(random.uniform(500_000, 120_000_000), 2)

        start = datetime(2020, 1, 1) + timedelta(days=random.randint(0, 2000))
        contract_len = random.choice([1, 2, 3, 4, 5])
        wage = round(random.uniform(200_000, 25_000_000), 2) if fee > 0 or transfer_type == "loan" else round(random.uniform(50_000, 2_000_000), 2)

        rows.append({
            "player_id": random.randint(1, 500),
            "player_name": f"Player_{random.randint(1, 500)}",
            "club_from_id": from_club[0],
            "club_from_name": from_club[1],
            "club_to_id": to_club[0],
            "club_to_name": to_club[1],
            "transfer_date": start.strftime("%Y-%m-%d"),
            "transfer_fee_eur": fee,
            "transfer_type": transfer_type,
            "contract_start": start.strftime("%Y-%m-%d"),
            "contract_end": (start + timedelta(days=365 * contract_len)).strftime("%Y-%m-%d"),
            "wage_eur_per_year": wage,
            "market_value_eur": round(fee * random.uniform(0.5, 1.5), 2) if fee > 0 else round(random.uniform(500_000, 80_000_000), 2),
            "currency": "EUR"
        })
    df = pd.DataFrame(rows)
    cache_path = _get_data_dir() / "transfermarkt_synthetic.csv"
    df.to_csv(cache_path, index=False)
    print(f"[TRANSFERMARKT] Generated {len(df)} synthetic transfer records")
    return df

def fetch_transfermarkt_data() -> pd.DataFrame:
    cache_path = _get_data_dir() / "transfermarkt_synthetic.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"[TRANSFERMARKT] Loaded {len(df)} records from local cache")
        return df
    return _generate_synthetic_transfers(150)
