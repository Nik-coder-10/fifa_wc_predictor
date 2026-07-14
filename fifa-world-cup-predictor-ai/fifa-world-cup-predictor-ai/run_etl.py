#!/usr/bin/env python3
"""
Run the ETL pipeline for FIFA World Cup Predictor AI.
1. Extract raw data from sources.
2. Transform into canonical schema.
3. Load into PostgreSQL.
4. Validate datasets.
5. Generate ETL report.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "etl"))

from etl.extract import extract_all
from etl.transform import run_all_transformations
from etl.load import load_all
from etl.report import generate_etl_report, print_report_summary


def main():
    print("[ETL] === EXTRACTION PHASE ===")
    raw_data = extract_all()
    print(f"[ETL] Extracted {len(raw_data)} sources.")
    for name, df in raw_data.items():
        print(f"  - {name}: {len(df)} rows, {len(df.columns) if not df.empty else 0} columns")

    print("\n[ETL] === TRANSFORMATION PHASE ===")
    transformed = run_all_transformations(raw_data)
    for name, df in transformed.items():
        print(f"  - {name}: {len(df)} rows")

    print("\n[ETL] === LOAD PHASE ===")
    load_all(transformed)

    print("\n[ETL] === VALIDATION & REPORTING ===")
    report = generate_etl_report(raw_data, transformed, output_dir="reports")
    print_report_summary(report)

    print("\n[ETL] Pipeline completed.")


if __name__ == "__main__":
    main()
