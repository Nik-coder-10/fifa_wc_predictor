"""
Ensemble prediction model for World Cup match outcomes.
Combines XGBoost, LightGBM, and Neural Network with confidence intervals.
Backtests on historical World Cup tournaments.
"""
import numpy as np
import pandas as pd
import json, os, warnings
from pathlib import Path
from copy import deepcopy
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "worldcup"

CLASS_NAMES = ["home_win", "draw", "away_win"]
STAGE_CATEGORIES = ["Group Stage", "Round of 16", "Quarter-Final",
                    "Semi-Final", "Final", "Third Place"]
BASE_FEATURES = ["strength_diff", "home_strength", "away_strength",
                 "is_knockout", "year_norm"]
FEATURE_COLS = BASE_FEATURES + [f"stage_{s}" for s in STAGE_CATEGORIES]


def load_match_data() -> pd.DataFrame:
    path = DATA_DIR / "training_match_outcome.csv"
    return pd.read_csv(path)


def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare feature matrix and target vector from match outcome data."""
    df = df.copy()
    df["year_norm"] = (df["tournament_year"] - 1930) / (2022 - 1930)
    y = np.argmax(df[["home_win", "draw", "away_win"]].values, axis=1)

    X = df[BASE_FEATURES].copy()
    stage_dummies = pd.get_dummies(df["stage"], prefix="stage")
    for cat in STAGE_CATEGORIES:
        col = f"stage_{cat}"
        if col not in stage_dummies.columns:
            stage_dummies[col] = 0
    X = pd.concat([X, stage_dummies[FEATURE_COLS[len(BASE_FEATURES):]]], axis=1)

    return X, y


def train_xgboost(X_train, y_train, **kwargs):
    params = {
        "n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
        "objective": "multi:softprob", "num_class": 3,
        "min_child_weight": 2, "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": 42, "verbosity": 0,
        **kwargs,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train, **kwargs):
    params = {
        "n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
        "objective": "multiclass", "num_class": 3,
        "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": 42, "verbosity": -1,
        **kwargs,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_neural_network(X_train, y_train, **kwargs):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu",
        learning_rate_init=0.001, max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        random_state=42, **kwargs,
    )
    model.fit(X_scaled, y_train)
    return model, scaler


def train_single_ensemble(X, y):
    """Train all three models on the given data."""
    xgb_model = train_xgboost(X, y)
    lgb_model = train_lightgbm(X, y)
    nn_model, scaler = train_neural_network(X, y)
    return {"xgb": xgb_model, "lgb": lgb_model, "nn": nn_model, "scaler": scaler}


def predict_ensemble(models, X):
    """Predict probabilities and per-model variance for confidence intervals."""
    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURE_COLS)
    X_np = df.values

    xgb_probs = models["xgb"].predict_proba(X_np)
    lgb_probs = models["lgb"].predict_proba(df)
    X_scaled = models["scaler"].transform(df)
    nn_probs = models["nn"].predict_proba(X_scaled)

    all_probs = np.stack([xgb_probs, lgb_probs, nn_probs], axis=-1)
    mean_probs = all_probs.mean(axis=-1)
    mean_probs = mean_probs / mean_probs.sum(axis=1, keepdims=True)
    std_probs = all_probs.std(axis=-1)

    ci_lower = np.clip(mean_probs - 1.96 * std_probs, 0, 1)
    ci_upper = np.clip(mean_probs + 1.96 * std_probs, 0, 1)

    return {
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "xgb_probs": xgb_probs,
        "lgb_probs": lgb_probs,
        "nn_probs": nn_probs,
    }


def compute_metrics(y_true, probs):
    """Compute accuracy, log loss, Brier score, and AUC."""
    y_true = np.asarray(y_true)
    y_pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)

    eps = 1e-15
    p = np.clip(probs, eps, 1 - eps)
    p = p / p.sum(axis=1, keepdims=True)

    present = set(y_true)
    labels = [0, 1, 2]
    ll = log_loss(y_true, p, labels=labels)

    brier = np.mean(np.sum((p - np.eye(3)[y_true]) ** 2, axis=1))

    auc = None
    if len(present) > 1:
        try:
            auc = roc_auc_score(y_true, p, multi_class="ovr", labels=labels)
        except Exception:
            pass

    return {"accuracy": round(acc, 4), "log_loss": round(ll, 4),
            "brier_score": round(brier, 4), "roc_auc": round(auc, 4) if auc is not None else None,
            "raw_accuracy": acc}


def ci_coverage(y_true, ci_lower, ci_upper):
    """
    Fraction of times the true class's probability CI covers the model's
    mean estimate (self-consistency check).
    """
    n = len(y_true)
    covered = 0
    for i in range(n):
        lo = ci_lower[i, y_true[i]]
        hi = ci_upper[i, y_true[i]]
        if lo <= 1/3 <= hi:
            covered += 1
    return covered / n


def backtest(n_bootstrap_iterations: int = 0):
    """
    Leave-one-tournament-out backtest.
    For each tournament year, train on all other years, predict on held-out year.
    Reports per-tournament and overall metrics.
    """
    df = load_match_data()
    X, y = prepare_features(df)
    years = sorted(df["tournament_year"].unique())

    results = []
    all_y_true, all_mean_probs = [], []
    all_ci_lower, all_ci_upper = [], []
    model_perf = {"xgb": [], "lgb": [], "nn": []}

    for holdout_year in years:
        train_idx = df["tournament_year"].values != holdout_year
        test_idx = df["tournament_year"].values == holdout_year

        X_train = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
        y_train = y[train_idx]
        X_test = X.iloc[test_idx] if hasattr(X, "iloc") else X[test_idx]
        y_test = y[test_idx]

        models = train_single_ensemble(X_train, y_train)
        preds = predict_ensemble(models, X_test)

        mean_probs = preds["mean_probs"]
        all_y_true.extend(y_test.tolist())
        all_mean_probs.append(mean_probs)
        all_ci_lower.append(preds["ci_lower"])
        all_ci_upper.append(preds["ci_upper"])

        metrics = compute_metrics(y_test, mean_probs)
        coverage = ci_coverage(y_test, preds["ci_lower"], preds["ci_upper"])

        xgb_m = compute_metrics(y_test, preds["xgb_probs"])
        lgb_m = compute_metrics(y_test, preds["lgb_probs"])
        nn_m = compute_metrics(y_test, preds["nn_probs"])
        model_perf["xgb"].append(xgb_m["raw_accuracy"])
        model_perf["lgb"].append(lgb_m["raw_accuracy"])
        model_perf["nn"].append(nn_m["raw_accuracy"])
        model_perf.setdefault("ensemble", []).append(metrics["raw_accuracy"])

        n_matches = len(y_test)
        y_pred = mean_probs.argmax(axis=1)
        correct = int((y_pred == y_test).sum())
        ci_width = (preds["ci_upper"] - preds["ci_lower"]).mean()

        results.append({
            "tournament_year": int(holdout_year),
            "n_matches": n_matches,
            "accuracy": metrics["accuracy"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "roc_auc": metrics["roc_auc"],
            "ci_coverage": round(coverage, 4),
            "avg_ci_width": round(float(ci_width), 4),
            "n_correct": correct,
            "xgb_accuracy": xgb_m["accuracy"],
            "lgb_accuracy": lgb_m["accuracy"],
            "nn_accuracy": nn_m["accuracy"],
        })

    all_y_true = np.array(all_y_true)
    all_mean_probs = np.vstack(all_mean_probs)
    all_ci_lower = np.vstack(all_ci_lower)
    all_ci_upper = np.vstack(all_ci_upper)

    overall = compute_metrics(all_y_true, all_mean_probs)
    overall["ci_coverage"] = round(ci_coverage(all_y_true, all_ci_lower, all_ci_upper), 4)
    overall["avg_ci_width"] = round(float((all_ci_upper - all_ci_lower).mean()), 4)
    overall["n_matches"] = len(all_y_true)

    model_summary = {}
    for name in ["xgb", "lgb", "nn", "ensemble"]:
        vals = model_perf.get(name, [])
        if vals:
            model_summary[name] = {
                "avg_accuracy": round(float(np.mean(vals)), 4),
                "std_accuracy": round(float(np.std(vals)), 4),
            }

    return {
        "per_tournament": results,
        "overall": overall,
        "model_comparison": model_summary,
        "n_tournaments": len(years),
    }


def train_final_ensemble():
    """Train the final ensemble on all available data."""
    df = load_match_data()
    X, y = prepare_features(df)
    models = train_single_ensemble(X, y)

    preds = predict_ensemble(models, X)
    metrics = compute_metrics(y, preds["mean_probs"])

    scaler_params = {
        "mean": models["scaler"].mean_.tolist(),
        "scale": models["scaler"].scale_.tolist(),
    }

    feature_importance = {}
    for name, model in [("xgb", models["xgb"]), ("lgb", models["lgb"])]:
        imp = model.feature_importances_
        feature_importance[name] = {
            k: round(float(v), 4) for k, v in
            sorted(zip(FEATURE_COLS, imp), key=lambda x: x[1], reverse=True)
        }

    return {
        "models": models,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "scaler": scaler_params,
    }


def save_backtest():
    """Run backtest and save results to JSON."""
    print("[ENSEMBLE] Running leave-one-tournament-out backtest...")
    bt = backtest()

    print("[ENSEMBLE] Training final ensemble on all data...")
    final = train_final_ensemble()

    report = {
        "backtest": {
            "overall": bt["overall"],
            "model_comparison": bt["model_comparison"],
            "n_tournaments": bt["n_tournaments"],
            "per_tournament": bt["per_tournament"],
        },
        "final_ensemble": {
            "metrics": final["metrics"],
            "feature_importance": final["feature_importance"],
        },
    }

    report_path = DATA_DIR.parent.parent / "reports" / "ensemble_backtest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[ENSEMBLE] Report saved -> {report_path}")

    per_tourn = bt["per_tournament"]
    print(f"\n  Overall: accuracy={bt['overall']['accuracy']}, "
          f"log_loss={bt['overall']['log_loss']}, "
          f"brier={bt['overall']['brier_score']}")
    print(f"  CI coverage={bt['overall']['ci_coverage']}, "
          f"avg_CI_width={bt['overall']['avg_ci_width']}")
    print(f"  Model comparison (avg accuracy):")
    for name, stats in bt["model_comparison"].items():
        print(f"    {name}: {stats['avg_accuracy']} +/- {stats['std_accuracy']}")
    best = max(per_tourn, key=lambda r: r['accuracy'])
    worst = min(per_tourn, key=lambda r: r['accuracy'])
    print(f"  Best tournament: {best['tournament_year']} (acc={best['accuracy']}, n={best['n_matches']})")
    print(f"  Worst tournament: {worst['tournament_year']} (acc={worst['accuracy']}, n={worst['n_matches']})")

    return report


def predict_match(home_team: str, away_team: str, stage: str,
                  tournament_year: int = 2026, models: dict = None):
    """Predict outcome for a single match with confidence intervals."""
    from .metadata import TEAM_STRENGTHS

    if models is None:
        final = train_final_ensemble()
        models = final["models"]

    home_str = TEAM_STRENGTHS.get(home_team, 60)
    away_str = TEAM_STRENGTHS.get(away_team, 60)
    strength_diff = home_str - away_str
    is_ko = 1 if any(k in str(stage) for k in ["Round of 16", "Quarter",
                                                 "Semi", "Final", "Third"]) else 0
    year_norm = (tournament_year - 1930) / (2022 - 1930)

    row = {"strength_diff": strength_diff, "home_strength": home_str,
           "away_strength": away_str, "is_knockout": is_ko,
           "year_norm": year_norm}
    for cat in STAGE_CATEGORIES:
        row[f"stage_{cat}"] = 1 if cat == stage else 0

    X = pd.DataFrame([row], columns=FEATURE_COLS)
    preds = predict_ensemble(models, X)
    probs = preds["mean_probs"][0]
    ci_low = preds["ci_lower"][0]
    ci_high = preds["ci_upper"][0]

    prediction = int(probs.argmax())
    result = {
        "match": f"{home_team} vs {away_team}",
        "stage": stage,
        "tournament_year": tournament_year,
        "prediction": CLASS_NAMES[prediction],
        "probabilities": {
            cls: {"mean": round(float(probs[i]), 4),
                  "ci_95_lower": round(float(ci_low[i]), 4),
                  "ci_95_upper": round(float(ci_high[i]), 4)}
            for i, cls in enumerate(CLASS_NAMES)
        },
    }
    return result


if __name__ == "__main__":
    save_backtest()
    print("\nSample prediction:")
    result = predict_match("Brazil", "Argentina", "Final", 2026)
    print(json.dumps(result, indent=2))
