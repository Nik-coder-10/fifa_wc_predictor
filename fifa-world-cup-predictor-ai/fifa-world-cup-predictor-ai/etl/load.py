"""
Load layer: insert transformed data into PostgreSQL using SQLAlchemy.
"""
import pandas as pd
from sqlalchemy import create_engine, inspect
import os

def get_engine():
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/worldcup"
    )
    return create_engine(db_url, echo=False, future=True)

def ensure_tables_exist(engine):
    inspector = inspect(engine)
    existing = inspector.get_table_names()
    return existing

def load_dataframe(df: pd.DataFrame, table_name: str, if_exists: str = "append"):
    if df.empty:
        print(f"[LOAD] Skipping {table_name}: empty DataFrame")
        return
    engine = get_engine()
    try:
        existing_cols = [c for c in df.columns if c != "id"]
        df_to_load = df[existing_cols] if "id" in df.columns else df
        df_to_load = df_to_load.where(pd.notna(df_to_load), None)
        df_to_load.to_sql(
            name=table_name,
            con=engine,
            if_exists=if_exists,
            index=False,
            method="multi"
        )
        print(f"[LOAD] Inserted {len(df_to_load)} rows into {table_name}")
    except Exception as e:
        print(f"[LOAD] Error loading {table_name}: {e}")


TABLE_MAP = {
    "player_stats": "player_forms",
    "team_stats": "team_stats",
    "injuries": "injuries",
    "transfers": "transfers",
    "contracts": "contracts",
    "market_values": "market_values",
    "youth_players": "youth_players",
}

def load_all(transformed: dict):
    engine = get_engine()
    existing_tables = ensure_tables_exist(engine)
    print(f"[LOAD] Existing tables: {existing_tables}")

    for src_key, df in transformed.items():
        tbl = TABLE_MAP.get(src_key)
        if not tbl:
            print(f"[LOAD] No table mapping for {src_key}")
            continue
        if tbl not in existing_tables:
            print(f"[LOAD] Table {tbl} does not exist in database. Skipping.")
            print(f"[LOAD] Run migrations first: database/migrations/02_etl_tables.sql")
            continue
        load_dataframe(df, tbl)

    print("[LOAD] Load phase complete.")

if __name__ == "__main__":
    from .extract import extract_all
    from .transform import run_all_transformations
    raw = extract_all()
    transformed = run_all_transformations(raw)
    load_all(transformed)
