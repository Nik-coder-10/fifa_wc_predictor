"""
Run comprehensive prediction explanations for 2030 World Cup.
Generates: feature importance, SHAP values, confidence intervals,
uncertainty estimates, and verification for all 9 prediction models.
"""
import sys, os, json, time
import pandas as pd
from pathlib import Path

BASE = r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai"
sys.path.insert(0, BASE)
os.chdir(BASE)

from worldcup.explain import run_all, REPORTS_DIR, DATA_DIR

YEAR = 2030

# Run all explanations (uses historical training data + 2030 reports)
report = run_all(year=YEAR)

# Also run against 2030-specific data where applicable
print(f"\n{'='*70}")
print(f"  2030-SPECIFIC EXPLANATIONS")
print(f"{'='*70}")

# Load 2030 ensemble predictions for per-match explanations
try:
    matches_2030 = pd.read_csv(DATA_DIR / str(YEAR) / "matches.csv")
    from worldcup.explain import explain_ensemble
    from worldcup.ensemble import FEATURE_COLS, CLASS_NAMES
    from worldcup.ensemble import load_match_data, prepare_features, train_single_ensemble

    df = load_match_data()
    X_base, y = prepare_features(df)
    models = train_single_ensemble(X_base, y)

    # Prepare 2030 match features
    X_2030 = pd.DataFrame(index=range(len(matches_2030)), columns=FEATURE_COLS).fillna(0.0)
    from worldcup.metadata import TEAM_STRENGTHS
    for i, (_, r) in enumerate(matches_2030.iterrows()):
        hs = TEAM_STRENGTHS.get(r["home_team"], 60)
        aws = TEAM_STRENGTHS.get(r["away_team"], 60)
        X_2030.loc[i, "strength_diff"] = hs - aws
        X_2030.loc[i, "home_strength"] = hs
        X_2030.loc[i, "away_strength"] = aws
        is_ko = 1 if str(r["stage"]) != "Group Stage" else 0
        X_2030.loc[i, "is_knockout"] = is_ko
        X_2030.loc[i, "year_norm"] = (YEAR - 1930) / (2022 - 1930)
        stage_cat = r["stage"]
        if "Round of 32" in str(stage_cat):
            stage_cat = "Round of 16"
        col = f"stage_{stage_cat}"
        if col in X_2030.columns:
            X_2030.loc[i, col] = 1.0

    match_info = matches_2030[["home_team", "away_team", "stage"]].copy()
    match_info["tournament_year"] = YEAR

    print(f"\n[2030] Ensemble explanations for {len(matches_2030)} matches...")
    ensemble_2030 = explain_ensemble(models, X_2030, match_info)
    out_path = REPORTS_DIR / f"explain_ensemble_{YEAR}.json"
    with open(out_path, "w") as f:
        json.dump(ensemble_2030, f, indent=2, default=str)
    print(f"  Saved: {out_path}")

    # Print top feature importance
    fi = ensemble_2030.get("feature_importance", {})
    top5 = fi.get("top_5", [])
    if top5:
        print("  Top 5 features:")
        for e in top5:
            print(f"    {e['feature']}: {e['importance']:.4f}")

    # Print CI summary
    ci = ensemble_2030.get("confidence_intervals", {})
    if ci:
        print(f"  Avg CI width: {ci.get('mean_ci_width', 'N/A')}")
        for cls in CLASS_NAMES:
            v = ci.get("avg_ci_width_by_class", {}).get(cls, None)
            if v is not None:
                print(f"    {cls}: {v}")

    # Print SHAP top features per class
    shap = ensemble_2030.get("shap", {})
    if shap and "error" not in shap:
        for cls in CLASS_NAMES:
            top5_shap = shap.get(cls, {}).get("top_5_features", [])
            if top5_shap:
                print(f"  SHAP top-5 ({cls}):")
                for e in top5_shap:
                    print(f"    {e['feature']}: {e['mean_abs_shap']:.4f}")

except Exception as e:
    print(f"  ERROR in 2030 ensemble explanation: {e}")
    import traceback
    traceback.print_exc()

print(f"\nDone.")
