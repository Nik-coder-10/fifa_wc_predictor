"""
Validation module for ETL pipeline.
Checks dataset integrity, missing values, and schema consistency.
"""
import pandas as pd
import numpy as np
from datetime import datetime


def validate_dataset(df: pd.DataFrame, name: str, expected_cols: list = None) -> dict:
    report = {
        "dataset": name,
        "timestamp": datetime.now().isoformat(),
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "missing_values": {},
        "missing_pct": {},
        "dtypes": {},
        "numeric_stats": {},
        "warnings": [],
        "errors": [],
    }

    if df.empty:
        report["warnings"].append(f"Dataset {name} is empty")
        return report

    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = round(null_count / len(df) * 100, 2)
        if null_count > 0:
            report["missing_values"][col] = null_count
            report["missing_pct"][col] = null_pct
        report["dtypes"][col] = str(df[col].dtype)

        if pd.api.types.is_numeric_dtype(df[col]):
            valid = df[col].dropna()
            if len(valid) > 0:
                report["numeric_stats"][col] = {
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "mean": round(float(valid.mean()), 4),
                    "median": round(float(valid.median()), 4),
                    "std": round(float(valid.std()), 4) if len(valid) > 1 else 0.0,
                }

    if expected_cols:
        missing_cols = set(expected_cols) - set(df.columns)
        extra_cols = set(df.columns) - set(expected_cols)
        if missing_cols:
            report["errors"].append(f"Missing expected columns: {missing_cols}")
        if extra_cols:
            report["warnings"].append(f"Unexpected columns: {extra_cols}")

    return report


def check_missing_values(df: pd.DataFrame, threshold: float = 50.0) -> list:
    warnings = []
    for col in df.columns:
        null_pct = df[col].isna().sum() / len(df) * 100
        if null_pct > threshold:
            warnings.append({
                "column": col,
                "missing_pct": round(null_pct, 2),
                "threshold": threshold,
                "action": f"Column {col} has {null_pct:.1f}% missing values (threshold: {threshold}%)"
            })
    return warnings


def verify_schema(df: pd.DataFrame, expected_schema: dict) -> list:
    violations = []
    for col, expected_dtype in expected_schema.items():
        if col not in df.columns:
            violations.append(f"Column {col} is missing")
            continue
        actual_dtype = df[col].dtype
        if expected_dtype == "numeric" and not pd.api.types.is_numeric_dtype(actual_dtype):
            violations.append(f"Column {col}: expected numeric, got {actual_dtype}")
        elif expected_dtype == "string" and not pd.api.types.is_object_dtype(actual_dtype):
            violations.append(f"Column {col}: expected string, got {actual_dtype}")
        elif expected_dtype == "datetime" and not pd.api.types.is_datetime64_any_dtype(actual_dtype):
            violations.append(f"Column {col}: expected datetime, got {actual_dtype}")
    return violations


def validate_all(transformed: dict) -> dict:
    expected_schemas = {
        "player_stats": {
            "player_id": "numeric", "minutes_played": "numeric", "goals": "numeric",
            "assists": "numeric", "xg": "numeric", "xg_assist": "numeric",
        },
        "team_stats": {
            "match_id": "numeric", "team_id": "numeric", "possession": "numeric",
            "shots": "numeric", "xg": "numeric",
        },
        "injuries": {
            "player_id": "numeric", "injury_type": "string", "severity": "string",
        },
        "transfers": {
            "player_id": "numeric", "transfer_fee_eur": "numeric",
            "transfer_date": "string", "transfer_type": "string",
        },
        "contracts": {
            "player_id": "numeric", "club_id": "numeric",
            "wage_eur_per_year": "numeric",
        },
        "market_values": {
            "player_id": "numeric", "value_eur": "numeric", "source": "string",
        },
        "youth_players": {
            "player_id": "numeric", "club_id": "numeric",
            "age": "numeric", "potential_rating": "numeric",
        },
    }

    results = {}
    for name, df in transformed.items():
        schema = expected_schemas.get(name, {})
        v = validate_dataset(df, name, expected_cols=list(schema.keys()))
        v["missing_warnings"] = check_missing_values(df)
        v["schema_violations"] = verify_schema(df, schema)
        results[name] = v

    return results
