"""Train and evaluate Persistence, Logistic Regression, and HistGradientBoosting models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate import compute_classification_metrics, select_best_f1_threshold
from features import FEATURE_COLUMNS, build_causal_features, chronological_split
from preprocess import preprocess_hourly

DEFAULT_CSV = ML_DIR / "data" / "hyderabad_hourly_2023_2025.csv"
ARTIFACT_PATH = ML_DIR / "artifacts" / "rain_model.joblib"
REPORTS_DIR = ML_DIR / "reports"


class PersistenceBaseline:
    """Predicts future 6h rain probability from whether rain occurred in the past 6 hours."""

    def __init__(self, rain_threshold_mm: float = 0.1) -> None:
        self.rain_threshold_mm = rain_threshold_mm
        self.p_if_recent_rain = 0.5
        self.p_if_dry = 0.05

    def fit(self, df: pd.DataFrame) -> "PersistenceBaseline":
        recent_rain = df["precip_roll_6h"] > self.rain_threshold_mm
        y = df["rain_next_6h"]
        self.p_if_recent_rain = float(y[recent_rain].mean()) if recent_rain.any() else float(y.mean())
        self.p_if_dry = float(y[~recent_rain].mean()) if (~recent_rain).any() else float(y.mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        recent_rain = df["precip_roll_6h"] > self.rain_threshold_mm
        probs = np.where(recent_rain, self.p_if_recent_rain, self.p_if_dry)
        return np.column_stack([1.0 - probs, probs])


def run_experiment(csv_path: Path = DEFAULT_CSV, save_artifact: bool = True) -> dict[str, Any]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found at {csv_path}. Run `python collect_data.py` first."
        )
    raw_df = pd.read_csv(csv_path)
    clean_df, prep_stats = preprocess_hourly(raw_df)
    feat_df = build_causal_features(clean_df)
    train_df, val_df, test_df = chronological_split(feat_df)

    X_train, y_train = train_df[FEATURE_COLUMNS].to_numpy(), train_df["rain_next_6h"].to_numpy()
    X_val, y_val = val_df[FEATURE_COLUMNS].to_numpy(), val_df["rain_next_6h"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS].to_numpy(), test_df["rain_next_6h"].to_numpy()

    # 1. Persistence baseline
    persistence = PersistenceBaseline().fit(train_df)
    p_val_pers = persistence.predict_proba(val_df)[:, 1]
    p_test_pers = persistence.predict_proba(test_df)[:, 1]
    th_pers = select_best_f1_threshold(y_val, p_val_pers)
    m_pers = compute_classification_metrics(y_test, p_test_pers, threshold=th_pers)

    # 2. Logistic Regression
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])
    logreg.fit(X_train, y_train)
    p_val_lr = logreg.predict_proba(X_val)[:, 1]
    p_test_lr = logreg.predict_proba(X_test)[:, 1]
    th_lr = select_best_f1_threshold(y_val, p_val_lr)
    m_lr = compute_classification_metrics(y_test, p_test_lr, threshold=th_lr)

    # 3. HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=30,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    p_val_hgb = hgb.predict_proba(X_val)[:, 1]
    p_test_hgb = hgb.predict_proba(X_test)[:, 1]
    th_hgb = select_best_f1_threshold(y_val, p_val_hgb)
    m_hgb = compute_classification_metrics(y_test, p_test_hgb, threshold=th_hgb)

    if save_artifact:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": hgb,
                "feature_columns": FEATURE_COLUMNS,
                "threshold": th_hgb,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            ARTIFACT_PATH,
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(csv_path.name),
        "location": "Hyderabad, India (17.3850°N, 78.4867°E)",
        "target": "rain_next_6h (cumulative precipitation > 0.1 mm in next 6 hours)",
        "preprocessing": prep_stats,
        "splits": {
            "train_rows": len(train_df),
            "train_range": [str(train_df["time"].min()), str(train_df["time"].max())],
            "val_rows": len(val_df),
            "val_range": [str(val_df["time"].min()), str(val_df["time"].max())],
            "test_rows": len(test_df),
            "test_range": [str(test_df["time"].min()), str(test_df["time"].max())],
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "models": {
            "Persistence Baseline": m_pers,
            "Logistic Regression": m_lr,
            "HistGradientBoosting": m_hgb,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# WeatherGPT ML Experiment — Short-Term 6-Hour Rainfall Prediction",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Source Data:** Open-Meteo Historical Weather Archive (`{report['dataset']}`, {report['location']})",
        f"- **Target:** `{report['target']}`",
        f"- **Chronological Splits (6h embargo between splits):**",
        f"  - Train: `{report['splits']['train_rows']}` rows ({report['splits']['train_range'][0]} to {report['splits']['train_range'][1]})",
        f"  - Val: `{report['splits']['val_rows']}` rows ({report['splits']['val_range'][0]} to {report['splits']['val_range'][1]})",
        f"  - Test: `{report['splits']['test_rows']}` rows ({report['splits']['test_range'][0]} to {report['splits']['test_range'][1]}), positive rate `{report['splits']['test_positive_rate']:.4f}`",
        "",
        "## Held-Out Test Set Results",
        "",
        "| Model | Threshold (Val F1) | Precision | Recall | F1 | PR-AUC | Brier Score | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["models"].items():
        md_lines.append(
            f"| {name} | {metrics['threshold']:.3f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | {metrics['pr_auc']:.4f} | {metrics['brier_score']:.4f} | {metrics['expected_calibration_error']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Limitations & Scope",
        "",
        "- Trained on single-location (Hyderabad) historical ERA5-derived archive data from Open-Meteo; models do not generalize without retraining to other climate zones.",
        "- Single-station surface features lack synoptic pressure fields, upper-air sounding, and Doppler radar data used by operational NWP models.",
        "- This experimental module is kept strictly separate from WeatherGPT's live Open-Meteo forecast endpoint and does not replace operational forecasts.",
    ])
    (REPORTS_DIR / "experiment_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate rainfall prediction models.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    out = run_experiment(csv_path=args.csv)
    print(json.dumps(out["models"], indent=2))
