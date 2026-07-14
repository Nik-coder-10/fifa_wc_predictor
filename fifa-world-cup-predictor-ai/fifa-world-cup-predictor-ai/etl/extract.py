"""
Extract layer: fetch raw data from each source.
"""
import pandas as pd
from .sources import fifa, uefa, transfermarkt, fbref, understat

def extract_fifa() -> pd.DataFrame:
    try:
        df = fifa.fetch_fifa_data()
        return df
    except Exception as e:
        print(f"[EXTRACT] FIFA error: {e}")
        return pd.DataFrame()

def extract_uefa() -> pd.DataFrame:
    try:
        df = uefa.fetch_uefa_data()
        return df
    except Exception as e:
        print(f"[EXTRACT] UEFA error: {e}")
        return pd.DataFrame()

def extract_transfermarkt() -> pd.DataFrame:
    try:
        df = transfermarkt.fetch_transfermarkt_data()
        return df
    except Exception as e:
        print(f"[EXTRACT] Transfermarkt error: {e}")
        return pd.DataFrame()

def extract_fbref() -> pd.DataFrame:
    try:
        df = fbref.fetch_fbref_data()
        return df
    except Exception as e:
        print(f"[EXTRACT] FBref error: {e}")
        return pd.DataFrame()

def extract_understat() -> pd.DataFrame:
    try:
        df = understat.fetch_understat_data()
        return df
    except Exception as e:
        print(f"[EXTRACT] Understat error: {e}")
        return pd.DataFrame()

def extract_all() -> dict:
    """
    Returns a dict mapping source name to DataFrame.
    """
    sources = {
        "fifa": extract_fifa(),
        "uefa": extract_uefa(),
        "transfermarkt": extract_transfermarkt(),
        "fbref": extract_fbref(),
        "understat": extract_understat()
    }
    return sources