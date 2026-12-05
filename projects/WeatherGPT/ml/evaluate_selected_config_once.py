"""Evaluate a validation-selected LSTM configuration once on held-out test data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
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
from search_lstm_hyperparameters import _sha256


def render_markdown(report: dict[str, Any]) -> str:
    m = report["held_out_metrics"]
    cfg = report["selected_config"]
    cm = m["confusion_matrix"]
    lines = [
        "# WeatherGPT — One-Time Held-Out Evaluation After Tuning",
        "",
        f"Dataset SHA-256: `{report['dataset_sha256']}`",
        f"Test window: {report['test_window'][0]} to {report['test_window'][1]} ({report['test_sequence_count']} contiguous 24-hour sequences; positive support {m['positive_support']}).",
        f"Validation-selected configuration: `{json.dumps(cfg, sort_keys=True)}`; validation F1 {report['selected_config_validation_f1']:.4f}; validation-selected threshold {report['validation_threshold']:.2f}.",
        "",
        "| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['brier_score']:.4f} | {m['expected_calibration_error']:.4f} |",
        "",
        f"Confusion matrix: TN {cm['tn']}, FP {cm['fp']}, FN {cm['fn']}, TP {cm['tp']}; held-out scoring calls: {report['held_out_scoring_calls']}.",
        "",
        report["limitation"],
    ]
    return "\n".join(lines) + "\n"


def evaluate_once(
    csv_path: Path,
    *,
    selection_path: Path,
    output_path: Path,
    seed: int = 42,
    max_epochs: int = 12,
    patience: int = 3,
    torch_threads: int = 1,
) -> dict[str, Any]:
    """Lock one selected configuration, then score the held-out test exactly once."""
    if not csv_path.is_file() or not selection_path.is_file():
        raise FileNotFoundError("Dataset and validation selection report are both required")
    output_path = output_path.resolve()
    lock_path = output_path.with_suffix(output_path.suffix + ".lock")
    if output_path.exists() or lock_path.exists():
        raise FileExistsError(f"Held-out evaluation is already locked or complete: {lock_path}")

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("held_out_data_used_for_selection") is not False or selection.get("held_out_test_scored") is not False:
        raise ValueError("Selection report must confirm that held-out rows did not inform selection or scoring")
    data_hash = _sha256(csv_path)
    if data_hash != selection.get("data", {}).get("sha256"):
        raise ValueError("Dataset checksum does not match the validation selection report")
    config = dict(selection["selected_config"])
    match = next((row for row in selection["candidates"] if row["config"] == config), None)
    if match is None:
        raise ValueError("Selected configuration is absent from the recorded candidate list")

    torch.set_num_threads(torch_threads)
    raw = pd.read_csv(csv_path)
    cleaned, preprocessing = preprocess_hourly(raw)
    features = build_causal_features(cleaned)
    train_df, val_df, test_df = chronological_split(features, train_frac=0.70, val_frac=0.15, embargo_hours=6)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_train, y_train, _ = build_hourly_sequences(train_df, scaled_features=train_scaled)
    X_val, y_val, _ = build_hourly_sequences(val_df, scaled_features=val_scaled)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, training = train_lstm_model(
        X_train, y_train, X_val, y_val,
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        lr=float(config["lr"]),
        batch_size=int(config["batch_size"]),
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=device,
    )
    validation_probs = predict_proba_batched(model, X_val, device)
    threshold = float(select_best_f1_threshold(y_val.astype(int), validation_probs))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("x", encoding="utf-8") as lock:
        lock.write(json.dumps({
            "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": data_hash,
            "selected_config": config,
            "validation_threshold": threshold,
            "held_out_scoring_started": True,
        }, indent=2) + "\n")

    # Held-out data is transformed only after config and threshold have been locked.
    test_scaled = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_test, y_test, test_times = build_hourly_sequences(test_df, scaled_features=test_scaled)
    probabilities = predict_proba_batched(model, X_test, device)
    metrics = compute_full_metrics(y_test.astype(int), probabilities, threshold=threshold)
    report = {
        "evaluation": "one-time held-out test evaluation after validation-only configuration selection",
        "dataset_sha256": data_hash,
        "selected_config": config,
        "selected_config_validation_f1": match["validation_f1"],
        "validation_threshold": threshold,
        "held_out_scoring_calls": 1,
        "held_out_metrics": metrics,
        "test_window": [str(test_times.min()), str(test_times.max())],
        "test_sequence_count": int(len(X_test)),
        "preprocessing": preprocessing,
        "training": {k: training[k] for k in ("best_epoch", "epochs_executed", "training_seconds", "device")},
        "limitation": "One location and one held-out period; not a generalization guarantee. The earlier baseline and multi-seed studies already used this same historical test period.",
    }
    with output_path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, indent=2) + "\n")
    output_path.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ML_DIR / "data" / "hyderabad_hourly_2023_2025.csv")
    parser.add_argument("--selection", type=Path, default=ML_DIR / "reports" / "lstm_hyperparameter_search.json")
    parser.add_argument("--output", type=Path, default=ML_DIR / "reports" / "lstm_selected_config_test_once.json")
    parser.add_argument("--max-epochs", type=int, default=12)
    args = parser.parse_args()
    result = evaluate_once(args.data, selection_path=args.selection, output_path=args.output, max_epochs=args.max_epochs)
    print(json.dumps({"selected_config": result["selected_config"], "held_out_metrics": result["held_out_metrics"], "report": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
