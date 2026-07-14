"""
ETL Report Generator.
Produces a comprehensive report of the ETL pipeline execution.
"""
from datetime import datetime
import json
import os

from .validate import validate_all


def generate_etl_report(raw_data: dict, transformed: dict, output_dir: str = None):
    report = {
        "pipeline": "FIFA World Cup Predictor AI - ETL Pipeline",
        "timestamp": datetime.now().isoformat(),
        "extraction": {
            "sources_extracted": len(raw_data),
            "source_details": {}
        },
        "transformation": {
            "tables_produced": len(transformed),
            "table_details": {}
        },
        "validation": {},
        "summary": {}
    }

    total_extracted = 0
    for name, df in raw_data.items():
        count = len(df)
        total_extracted += count
        report["extraction"]["source_details"][name] = {
            "rows": count,
            "columns": list(df.columns) if not df.empty else [],
            "status": "ok" if not df.empty else "empty"
        }

    total_transformed = 0
    for name, df in transformed.items():
        count = len(df)
        total_transformed += count
        report["transformation"]["table_details"][name] = {
            "rows": count,
            "columns": list(df.columns) if not df.empty else [],
            "status": "ok" if not df.empty else "empty"
        }

    validation_results = validate_all(transformed)
    report["validation"] = validation_results

    total_warnings = 0
    total_errors = 0
    for name, v in validation_results.items():
        total_warnings += len(v.get("warnings", []))
        total_errors += len(v.get("errors", []))
        total_warnings += len(v.get("missing_warnings", []))
        total_errors += len(v.get("schema_violations", []))

    report["summary"] = {
        "total_sources": len(raw_data),
        "total_extracted_rows": total_extracted,
        "total_tables": len(transformed),
        "total_transformed_rows": total_transformed,
        "total_warnings": total_warnings,
        "total_errors": total_errors,
        "overall_status": "PASS" if total_errors == 0 else "FAIL"
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"etl_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[REPORT] Written to {path}")

    return report


def print_report_summary(report: dict):
    summary = report.get("summary", {})
    print("=" * 60)
    print(f"  ETL Pipeline Report - {report['timestamp']}")
    print("=" * 60)
    print(f"  Sources extracted:  {summary.get('total_sources', 0)}")
    print(f"  Total rows extracted: {summary.get('total_extracted_rows', 0)}")
    print(f"  Tables produced:    {summary.get('total_tables', 0)}")
    print(f"  Total rows loaded:  {summary.get('total_transformed_rows', 0)}")
    print(f"  Warnings:           {summary.get('total_warnings', 0)}")
    print(f"  Errors:             {summary.get('total_errors', 0)}")
    status = summary.get("overall_status", "UNKNOWN")
    if status == "PASS":
        print(f"  Overall Status:     \033[92m{status}\033[0m (PASS)")
    else:
        print(f"  Overall Status:     \033[91m{status}\033[0m (FAIL)")
    print("=" * 60)

    for name, v in report.get("validation", {}).items():
        if v.get("errors") or v.get("schema_violations"):
            print(f"\n  \033[91m[FAIL]\033[0m {name}: {len(v.get('schema_violations', []))} schema violations, {len(v.get('errors', []))} errors")
        elif v.get("warnings") or v.get("missing_warnings"):
            print(f"  \033[93m[WARN]\033[0m {name}: {len(v.get('missing_warnings', []))} missing value warnings")
        else:
            print(f"  \033[92m[PASS]\033[0m {name}")
