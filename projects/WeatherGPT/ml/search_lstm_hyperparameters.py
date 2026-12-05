"""Tune a small, predeclared LSTM configuration set using train/validation only.

The script uses the shared chronological splitter but never predicts on, computes
metrics from, or reports held-out test samples. It writes validation-only results
so the later frozen evaluation remains separate from model selection.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate import select_best_f1_threshold
from features import FEATURE_COLUMNS, build_causal_features, chronological_split
from lstm_train import build_hourly_sequences, compute_full_metrics, predict_proba_batched, train_lstm_model
from preprocess import preprocess_hourly


@dataclass(frozen=True)
class LSTMConfig:
    hidden_size: int
    num_layers: int
    dropout: float
    lr: float
    batch_size: int


# Small, declared candidate set varies all requested hyperparameter families.
CANDIDATES = (
    LSTMConfig(32, 1, 0.1, 1e-3, 128),
    LSTMConfig(32, 2, 0.3, 1e-3, 128),
    LSTMConfig(64, 1, 0.1, 5e-4, 128),
    LSTMConfig(64, 2, 0.3, 1e-3, 128),  # documented baseline configuration
    LSTMConfig(64, 2, 0.3, 5e-4, 64),
    LSTMConfig(96, 2, 0.2, 1e-3, 64),
)


def select_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Sort by validation F1, then AP, then fewer parameters, then config JSON."""
    if not results:
        raise ValueError("At least one validation result is required")

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        cfg = row["config"]
        parameter_count = int(row["parameter_count"])
        canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
        return (-float(row["validation_f1"]), -float(row["validation_pr_auc"]), parameter_count, canonical)

    return min(results, key=key)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_markdown(report: dict[str, Any]) -> str:
    rows = [
        "# WeatherGPT LSTM Hyperparameter Search",
        "",
        f"Dataset SHA-256: `{report['data']['sha256']}`; rows: {report['data']['raw_rows']}",
        f"Train/validation rows: {report['data']['train_rows']} / {report['data']['validation_rows']}; sequences: {report['data']['train_sequences']} / {report['data']['validation_sequences']}.",
        "",
        "The search used six predeclared configurations, seed 42, a 12-epoch ceiling and validation-loss early stopping. It fitted scaling on training data only, selected each candidate's F1 threshold on validation predictions, and did not score or report the held-out test split.",
        "",
        "| Hidden | Layers | Dropout | Learning rate | Batch | Val threshold | Val F1 | Val PR-AUC | Val Brier | Epochs | Train seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["candidates"]:
        c = item["config"]
        rows.append(
            f"| {c['hidden_size']} | {c['num_layers']} | {c['dropout']:.2f} | {c['lr']:.4g} | {c['batch_size']} | {item['validation_threshold']:.2f} | {item['validation_f1']:.4f} | {item['validation_pr_auc']:.4f} | {item['validation_brier_score']:.4f} | {item['epochs_executed']} | {item['training_seconds']:.2f} |"
        )
    selected = report["selected_config"]
    rows.extend([
        "",
        f"Selected by the registered rule: `{json.dumps(selected, sort_keys=True)}`.",
        f"Selected validation metrics: threshold {report['selected_validation_metrics']['validation_threshold']:.2f}, F1 {report['selected_validation_metrics']['validation_f1']:.4f}, PR-AUC {report['selected_validation_metrics']['validation_pr_auc']:.4f}, Brier {report['selected_validation_metrics']['validation_brier_score']:.4f}.",
        "",
        "This is validation performance on one temporal window, not an unbiased generalization estimate. See `lstm_selected_config_test_once.json` for the separate one-time held-out evaluation.",
    ])
    return "\n".join(rows) + "\n"


def run_search(
    csv_path: Path,
    *,
    output_path: Path,
    candidates: tuple[LSTMConfig, ...] = CANDIDATES,
    seed: int = 42,
    max_epochs: int = 12,
    patience: int = 3,
    torch_threads: int = 1,
) -> dict[str, Any]:
    """Fit candidates and score only their validation predictions."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    if not candidates or min(seed, max_epochs, patience, torch_threads) < 1:
        raise ValueError("Candidates and positive seed/training/thread settings are required")

    torch.set_num_threads(torch_threads)
    raw = pd.read_csv(csv_path)
    cleaned, preprocessing = preprocess_hourly(raw)
    features = build_causal_features(cleaned)
    train_df, val_df, _ = chronological_split(features, train_frac=0.70, val_frac=0.15, embargo_hours=6)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_train, y_train, _ = build_hourly_sequences(train_df, scaled_features=train_scaled)
    X_val, y_val, _ = build_hourly_sequences(val_df, scaled_features=val_scaled)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows: list[dict[str, Any]] = []
    for config in candidates:
        started = time.perf_counter()
        model, training = train_lstm_model(
            X_train,
            y_train,
            X_val,
            y_val,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            lr=config.lr,
            batch_size=config.batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
            device=device,
        )
        probabilities = predict_proba_batched(model, X_val, device)
        threshold = select_best_f1_threshold(y_val.astype(int), probabilities)
        metrics = compute_full_metrics(y_val.astype(int), probabilities, threshold=threshold)
        rows.append({
            "config": asdict(config),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "validation_threshold": float(threshold),
            "validation_f1": float(metrics["f1"]),
            "validation_pr_auc": float(metrics["pr_auc"]),
            "validation_brier_score": float(metrics["brier_score"]),
            "validation_loss_best_epoch": int(training["best_epoch"]),
            "epochs_executed": int(training["epochs_executed"]),
            "training_seconds": round(float(time.perf_counter() - started), 3),
        })
        del model

    selected = select_candidate(rows)
    report = {
        "study": "predeclared LSTM hyperparameter selection using train and validation only",
        "held_out_data_used_for_selection": False,
        "held_out_test_scored": False,
        "selection_rule": "maximize validation F1 at each candidate's validation-selected threshold; ties: higher validation PR-AUC, fewer trainable parameters, then ascending canonical JSON config",
        "data": {
            "filename": csv_path.name,
            "sha256": _sha256(csv_path),
            "source": "Open-Meteo Historical Weather Archive API",
            "license": "CC BY 4.0",
            "raw_rows": int(len(raw)),
            "preprocessing": preprocessing,
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "train_sequences": int(len(X_train)),
            "validation_sequences": int(len(X_val)),
        },
        "settings": {"seed": seed, "max_epochs": max_epochs, "patience": patience, "torch_threads": torch_threads, "device": str(device)},
        "candidates": rows,
        "selected_config": selected["config"],
        "selected_validation_metrics": {k: selected[k] for k in ("validation_threshold", "validation_f1", "validation_pr_auc", "validation_brier_score")},
        "limitations": "Exploratory selection on one fixed temporal validation window; validation performance is not an unbiased estimate of generalization. A separate frozen model and protocol are required before one-time held-out evaluation.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output_path.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ML_DIR / "data" / "hyderabad_hourly_2023_2025.csv")
    parser.add_argument("--output", type=Path, default=ML_DIR / "reports" / "lstm_hyperparameter_search.json")
    parser.add_argument("--max-epochs", type=int, default=12)
    args = parser.parse_args()
    report = run_search(args.data, output_path=args.output, max_epochs=args.max_epochs)
    print(json.dumps({"selected_config": report["selected_config"], "selected_validation_metrics": report["selected_validation_metrics"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
