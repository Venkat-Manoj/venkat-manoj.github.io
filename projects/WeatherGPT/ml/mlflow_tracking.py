"""Reproducible local MLflow experiment tracking for WeatherGPT rainfall models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate import select_best_f1_threshold
from features import FEATURE_COLUMNS, assert_chronological_no_leakage, build_causal_features, chronological_split
from lstm_train import (
    DEFAULT_CSV,
    REPORTS_DIR,
    build_hourly_sequences,
    compute_full_metrics,
    compute_sha256,
    plot_confusion_matrix,
    plot_loss_curves,
    predict_proba_batched,
    set_reproducible_seed,
    train_lstm_model,
)
from preprocess import preprocess_hourly

EXPERIMENT_NAME = "WeatherGPT-Rainfall-Prediction"
DEFAULT_TRACKING_DIR = ML_DIR / "mlruns"
DEFAULT_ARTIFACT_DIR = ML_DIR / "mlartifacts"


def get_tracking_uri(tracking_dir: Path = DEFAULT_TRACKING_DIR) -> str:
    """Return local FileStore MLflow tracking URI."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return tracking_dir.resolve().as_uri()


def _ensure_experiment(client: MlflowClient, name: str, artifact_dir: Path) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name=name, artifact_location=artifact_dir.resolve().as_uri())


def _log_common_dataset_context(csv_path: Path, dataset_sha256: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, seed: int) -> None:
    mlflow.set_tags({
        "dataset_name": csv_path.name,
        "dataset_sha256": dataset_sha256,
        "location": "Hyderabad, India (17.3850N, 78.4867E)",
        "target": "rain_next_6h (>0.1mm)",
        "feature_count": str(len(FEATURE_COLUMNS)),
    })
    mlflow.log_params({
        "dataset_name": csv_path.name,
        "dataset_sha256_prefix": dataset_sha256[:16],
        "seed": seed,
        "train_frac": 0.70,
        "val_frac": 0.15,
        "embargo_hours": 6,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": ",".join(FEATURE_COLUMNS),
        "train_range": f"{train_df['time'].min()}..{train_df['time'].max()}",
        "val_range": f"{val_df['time'].min()}..{val_df['time'].max()}",
        "test_range": f"{test_df['time'].min()}..{test_df['time'].max()}",
    })


def _log_classification_metrics(prefix: str, metrics: dict[str, Any]) -> None:
    cm = metrics["confusion_matrix"]
    mlflow.log_metrics({
        f"{prefix}_threshold": float(metrics["threshold"]),
        f"{prefix}_accuracy": float(metrics["accuracy"]),
        f"{prefix}_precision": float(metrics["precision"]),
        f"{prefix}_recall": float(metrics["recall"]),
        f"{prefix}_f1": float(metrics["f1"]),
        f"{prefix}_roc_auc": float(metrics["roc_auc"]),
        f"{prefix}_pr_auc": float(metrics["pr_auc"]),
        f"{prefix}_brier_score": float(metrics["brier_score"]),
        f"{prefix}_ece": float(metrics["expected_calibration_error"]),
        f"{prefix}_tn": float(cm["tn"]),
        f"{prefix}_fp": float(cm["fp"]),
        f"{prefix}_fn": float(cm["fn"]),
        f"{prefix}_tp": float(cm["tp"]),
    })


def run_weathergpt_mlflow_tracking(
    csv_path: Path = DEFAULT_CSV,
    *,
    tracking_dir: Path = DEFAULT_TRACKING_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    reports_dir: Path = REPORTS_DIR,
    tracking_uri: str | None = None,
    seed: int = 42,
    seq_len: int = 24,
    max_epochs: int = 40,
    patience: int = 7,
) -> dict[str, Any]:
    """Execute and log Logistic Regression, HistGradientBoosting, and PyTorch LSTM runs to MLflow."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    set_reproducible_seed(seed)
    dataset_sha256 = compute_sha256(csv_path)
    raw_df = pd.read_csv(csv_path)
    clean_df, _ = preprocess_hourly(raw_df)
    feat_df = build_causal_features(clean_df)
    train_df, val_df, test_df = chronological_split(feat_df, train_frac=0.70, val_frac=0.15, embargo_hours=6)
    assert_chronological_no_leakage(train_df, val_df, test_df)

    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["rain_next_6h"].to_numpy()
    X_val = val_df[FEATURE_COLUMNS].to_numpy()
    y_val = val_df["rain_next_6h"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].to_numpy()
    y_test = test_df["rain_next_6h"].to_numpy()

    resolved_uri = tracking_uri or get_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    experiment_id = _ensure_experiment(client, EXPERIMENT_NAME, artifact_dir)
    mlflow.set_experiment(EXPERIMENT_NAME)

    logged_run_ids: list[str] = []

    # 1. Logistic Regression
    with mlflow.start_run(run_name="Logistic_Regression") as run:
        t0 = time.perf_counter()
        logreg = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ])
        logreg.fit(X_train, y_train)
        duration = round(time.perf_counter() - t0, 4)

        val_probs = logreg.predict_proba(X_val)[:, 1]
        best_th = select_best_f1_threshold(y_val, val_probs)
        val_m = compute_full_metrics(y_val, val_probs, threshold=best_th)
        test_m = compute_full_metrics(y_test, logreg.predict_proba(X_test)[:, 1], threshold=best_th)

        _log_common_dataset_context(csv_path, dataset_sha256, train_df, val_df, test_df, seed)
        mlflow.log_params({
            "model_family": "LogisticRegression",
            "C": 1.0,
            "max_iter": 1000,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
        })
        mlflow.log_metric("training_seconds", duration)
        _log_classification_metrics("val", val_m)
        _log_classification_metrics("test", test_m)
        mlflow.sklearn.log_model(
            logreg,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
        )
        if (reports_dir / "experiment_report.json").exists():
            mlflow.log_artifact(str(reports_dir / "experiment_report.json"), artifact_path="reports")
        logged_run_ids.append(run.info.run_id)

    # 2. HistGradientBoosting
    with mlflow.start_run(run_name="HistGradientBoosting") as run:
        t0 = time.perf_counter()
        hgb = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=30,
            random_state=seed,
        )
        hgb.fit(X_train, y_train)
        duration = round(time.perf_counter() - t0, 4)

        val_probs = hgb.predict_proba(X_val)[:, 1]
        best_th = select_best_f1_threshold(y_val, val_probs)
        val_m = compute_full_metrics(y_val, val_probs, threshold=best_th)
        test_m = compute_full_metrics(y_test, hgb.predict_proba(X_test)[:, 1], threshold=best_th)

        _log_common_dataset_context(csv_path, dataset_sha256, train_df, val_df, test_df, seed)
        mlflow.log_params({
            "model_family": "HistGradientBoostingClassifier",
            "max_iter": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "min_samples_leaf": 30,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
        })
        mlflow.log_metric("training_seconds", duration)
        _log_classification_metrics("val", val_m)
        _log_classification_metrics("test", test_m)
        mlflow.sklearn.log_model(
            hgb,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
        )
        if (reports_dir / "experiment_report.json").exists():
            mlflow.log_artifact(str(reports_dir / "experiment_report.json"), artifact_path="reports")
        if (reports_dir / "experiment_report.md").exists():
            mlflow.log_artifact(str(reports_dir / "experiment_report.md"), artifact_path="reports")
        logged_run_ids.append(run.info.run_id)

    # 3. PyTorch LSTM (24h sequence)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_val_sc = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_test_sc = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))

    X_tr_seq, y_tr_seq, _ = build_hourly_sequences(train_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_train_sc)
    X_va_seq, y_va_seq, _ = build_hourly_sequences(val_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_val_sc)
    X_te_seq, y_te_seq, _ = build_hourly_sequences(test_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_test_sc)

    with mlflow.start_run(run_name="PyTorch_LSTM_24h") as run:
        model, summary = train_lstm_model(
            X_tr_seq,
            y_tr_seq,
            X_va_seq,
            y_va_seq,
            hidden_size=64,
            num_layers=2,
            dropout=0.3,
            lr=1e-3,
            weight_decay=1e-4,
            batch_size=128,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
        )
        device = torch.device(summary["device"])
        val_probs = predict_proba_batched(model, X_va_seq, device)
        best_th = select_best_f1_threshold(y_va_seq.astype(int), val_probs)
        val_m = compute_full_metrics(y_va_seq, val_probs, threshold=best_th)
        test_m = compute_full_metrics(y_te_seq, predict_proba_batched(model, X_te_seq, device), threshold=best_th)

        _log_common_dataset_context(csv_path, dataset_sha256, train_df, val_df, test_df, seed)
        mlflow.log_params({
            "model_family": "RainfallLSTM",
            "seq_len": seq_len,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "optimizer": "AdamW",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 128,
            "max_epochs": max_epochs,
            "patience": patience,
            "pos_weight": summary["pos_weight"],
            "train_sequences": len(X_tr_seq),
            "val_sequences": len(X_va_seq),
            "test_sequences": len(X_te_seq),
            "device": summary["device"],
        })
        for ep in summary["history"]:
            step = int(ep["epoch"])
            mlflow.log_metrics(
                {
                    "epoch_train_loss": ep["train_loss"],
                    "epoch_val_loss": ep["val_loss"],
                    "epoch_val_pr_auc": ep["val_pr_auc"],
                },
                step=step,
            )
        mlflow.log_metrics({
            "training_seconds": summary["training_seconds"],
            "epochs_executed": summary["epochs_executed"],
            "best_epoch": summary["best_epoch"],
            "best_val_loss": summary["best_val_loss"],
        })
        _log_classification_metrics("val", val_m)
        _log_classification_metrics("test", test_m)
        mlflow.pytorch.log_model(
            model.cpu(),
            name="model",
            serialization_format="pickle",
            input_example=X_tr_seq[:2],
            pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", f"numpy=={np.__version__}"],
        )
        ckpt_path = ML_DIR / "artifacts" / "lstm_rain_model.pt"
        if ckpt_path.exists():
            mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoint")

        for report_file in [
            "lstm_experiment_report.json",
            "lstm_experiment_report.md",
            "lstm_metrics.csv",
            "lstm_loss_curve.png",
            "lstm_confusion_matrix.png",
        ]:
            fpath = reports_dir / report_file
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="reports")
        logged_run_ids.append(run.info.run_id)

    # Dynamically query MLflow API to verify runs (never hardcoded counts).
    runs = client.search_runs(experiment_ids=[experiment_id], order_by=["attributes.start_time ASC"])
    verified_runs = [
        {
            "run_id": r.info.run_id,
            "run_name": r.info.run_name,
            "status": r.info.status,
            "model_family": r.data.params.get("model_family"),
            "test_f1": r.data.metrics.get("test_f1"),
            "test_pr_auc": r.data.metrics.get("test_pr_auc"),
            "test_roc_auc": r.data.metrics.get("test_roc_auc"),
            "test_brier_score": r.data.metrics.get("test_brier_score"),
            "training_seconds": r.data.metrics.get("training_seconds"),
            "artifact_count": len(client.list_artifacts(r.info.run_id)),
        }
        for r in runs
    ]
    verification = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": resolved_uri,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": experiment_id,
        "verified_run_count": len(verified_runs),
        "runs": verified_runs,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "mlflow_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Log WeatherGPT baseline and LSTM runs to local MLflow.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--tracking-dir", type=Path, default=DEFAULT_TRACKING_DIR)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_weathergpt_mlflow_tracking(
        csv_path=args.csv, tracking_dir=args.tracking_dir, tracking_uri=args.tracking_uri, seed=args.seed
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
