"""Run fixed-seed rainfall experiments with chronological block-bootstrap uncertainty."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate import select_best_f1_threshold
from features import FEATURE_COLUMNS, build_causal_features, chronological_split
from lstm_train import (
    build_hourly_sequences,
    compute_full_metrics,
    predict_proba_batched,
    set_reproducible_seed,
    train_lstm_model,
)
from preprocess import preprocess_hourly
from train import PersistenceBaseline

DEFAULT_CSV = ML_DIR / "data" / "hyderabad_hourly_2023_2025.csv"
DEFAULT_OUTPUT = ML_DIR / "reports" / "multiseed_robustness.json"
DEFAULT_SEEDS = (7, 21, 42, 87, 133)
CI_METRICS = ("f1", "pr_auc", "brier_score")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def moving_block_indices(sample_count: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Return circular moving-block bootstrap indices with the original sample count."""
    if sample_count < 1 or block_size < 1:
        raise ValueError("sample_count and block_size must be positive")
    blocks_needed = int(np.ceil(sample_count / block_size))
    starts = rng.integers(0, sample_count, size=blocks_needed)
    offsets = np.arange(block_size)
    return np.concatenate([(start + offsets) % sample_count for start in starts])[:sample_count]


def _metric_values(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_binary = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_binary, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if np.any(y_true) else 0.0,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def temporal_seed_bootstrap(
    predictions: list[dict[str, Any]],
    *,
    block_size: int,
    iterations: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Nested seed and time-block resampling for a CI on mean test metrics."""
    if not predictions or iterations < 1:
        raise ValueError("predictions and a positive bootstrap iteration count are required")
    rng = np.random.default_rng(seed)
    per_metric: dict[str, list[float]] = {metric: [] for metric in CI_METRICS}
    run_count = len(predictions)
    for _ in range(iterations):
        selected_runs = rng.integers(0, run_count, size=run_count)
        replicate = {metric: [] for metric in CI_METRICS}
        for run_index in selected_runs:
            run = predictions[int(run_index)]
            indices = moving_block_indices(len(run["y_true"]), block_size, rng)
            values = _metric_values(run["y_true"][indices], run["y_prob"][indices], run["threshold"])
            for metric in CI_METRICS:
                replicate[metric].append(values[metric])
        for metric in CI_METRICS:
            per_metric[metric].append(float(np.mean(replicate[metric])))
    return {
        metric: {
            "lower_95": round(float(np.quantile(values, 0.025)), 4),
            "upper_95": round(float(np.quantile(values, 0.975)), 4),
        }
        for metric, values in per_metric.items()
    }


def _aligned_targets(frame: pd.DataFrame, times: pd.DatetimeIndex) -> np.ndarray:
    return frame.set_index("time").loc[times, "rain_next_6h"].to_numpy(dtype=int)


def run_multiseed_study(
    csv_path: Path,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    block_hours: int = 168,
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 20261205,
    max_epochs: int = 40,
    torch_threads: int = 1,
) -> dict[str, Any]:
    """Fit fixed models on train/validation; summarize the test only after all fits finish."""
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least three unique seeds")
    if min(block_hours, bootstrap_iterations, max_epochs, torch_threads) < 1:
        raise ValueError("block_hours, bootstrap_iterations, max_epochs, and torch_threads must be positive")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    torch.set_num_threads(torch_threads)
    dataset_hash = sha256_file(csv_path)
    raw = pd.read_csv(csv_path)
    cleaned, preprocessing = preprocess_hourly(raw)
    features = build_causal_features(cleaned)
    train_df, val_df, test_df = chronological_split(features, train_frac=0.70, val_frac=0.15, embargo_hours=6)

    # Fit the scaler only on train and build contiguous sequence windows within each split.
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    test_scaled = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_train_seq, y_train_seq, ts_train = build_hourly_sequences(train_df, scaled_features=train_scaled)
    X_val_seq, y_val_seq, ts_val = build_hourly_sequences(val_df, scaled_features=val_scaled)
    X_test_seq, y_test_seq, ts_test = build_hourly_sequences(test_df, scaled_features=test_scaled)
    if not (ts_train.max() < ts_val.min() < ts_val.max() < ts_test.min()):
        raise AssertionError("Sequence split boundary leakage detected")
    one_hour_ns = np.int64(3600 * 10**9)
    if not np.all(np.diff(ts_test.asi8) == one_hour_ns):
        raise AssertionError("Test sequence timestamps contain a gap")

    y_val = _aligned_targets(val_df, ts_val)
    y_test = _aligned_targets(test_df, ts_test)
    if not np.array_equal(y_test, y_test_seq.astype(int)):
        raise AssertionError("Tabular and sequence test targets do not align")
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["rain_next_6h"].to_numpy(dtype=int)
    X_val = val_df.set_index("time").loc[ts_val, FEATURE_COLUMNS].to_numpy()
    X_test = test_df.set_index("time").loc[ts_test, FEATURE_COLUMNS].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    persistence = PersistenceBaseline().fit(train_df)
    p_val = persistence.predict_proba(val_df.set_index("time").loc[ts_val])[:, 1]
    p_test = persistence.predict_proba(test_df.set_index("time").loc[ts_test])[:, 1]
    persistence_threshold = select_best_f1_threshold(y_val, p_val)
    pending: dict[str, list[dict[str, Any]]] = {
        "Persistence Baseline": [{
            "seed": None,
            "threshold": persistence_threshold,
            "validation_f1": float(compute_full_metrics(y_val, p_val, threshold=persistence_threshold)["f1"]),
            "y_true": y_test.copy(),
            "y_prob": p_test.astype(float),
            "training_seconds": 0.0,
            "best_epoch": None,
        }],
        "Logistic Regression": [],
        "HistGradientBoosting": [],
        "PyTorch LSTM (24h seq)": [],
    }

    for seed in seeds:
        set_reproducible_seed(seed)
        started = time.perf_counter()
        logistic = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ])
        logistic.fit(X_train, y_train)
        logistic_val = logistic.predict_proba(X_val)[:, 1]
        logistic_threshold = select_best_f1_threshold(y_val, logistic_val)
        logistic_test = logistic.predict_proba(X_test)[:, 1]
        pending["Logistic Regression"].append({
            "seed": seed,
            "threshold": logistic_threshold,
            "validation_f1": float(compute_full_metrics(y_val, logistic_val, threshold=logistic_threshold)["f1"]),
            "y_true": y_test.copy(),
            "y_prob": logistic_test.astype(float),
            "training_seconds": round(time.perf_counter() - started, 3),
            "best_epoch": None,
        })

        started = time.perf_counter()
        hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=30, random_state=seed
        )
        hgb.fit(X_train, y_train)
        hgb_val = hgb.predict_proba(X_val)[:, 1]
        hgb_threshold = select_best_f1_threshold(y_val, hgb_val)
        hgb_test = hgb.predict_proba(X_test)[:, 1]
        pending["HistGradientBoosting"].append({
            "seed": seed,
            "threshold": hgb_threshold,
            "validation_f1": float(compute_full_metrics(y_val, hgb_val, threshold=hgb_threshold)["f1"]),
            "y_true": y_test.copy(),
            "y_prob": hgb_test.astype(float),
            "training_seconds": round(time.perf_counter() - started, 3),
            "best_epoch": None,
        })

        lstm, train_summary = train_lstm_model(
            X_train_seq, y_train_seq, X_val_seq, y_val_seq,
            max_epochs=max_epochs, seed=seed, device=device,
        )
        lstm_val = predict_proba_batched(lstm, X_val_seq, device)
        lstm_threshold = select_best_f1_threshold(y_val_seq.astype(int), lstm_val)
        lstm_test = predict_proba_batched(lstm, X_test_seq, device)
        pending["PyTorch LSTM (24h seq)"].append({
            "seed": seed,
            "threshold": lstm_threshold,
            "validation_f1": float(compute_full_metrics(y_val_seq, lstm_val, threshold=lstm_threshold)["f1"]),
            "y_true": y_test_seq.astype(int).copy(),
            "y_prob": lstm_test.astype(float),
            "training_seconds": float(train_summary["training_seconds"]),
            "best_epoch": int(train_summary["best_epoch"]),
            "epochs_executed": int(train_summary["epochs_executed"]),
        })
        del logistic, hgb, lstm

    # Do not examine aggregate test results until every fixed training seed has completed.
    model_results: dict[str, Any] = {}
    for model_name, runs in pending.items():
        scored = []
        for run in runs:
            metrics = compute_full_metrics(run["y_true"], run["y_prob"], threshold=run["threshold"])
            scored.append({
                **{key: value for key, value in run.items() if key not in {"y_true", "y_prob"}},
                "test_metrics": metrics,
            })
        mean_metrics = {}
        for metric in CI_METRICS:
            values = [float(run["test_metrics"][metric]) for run in scored]
            mean_metrics[metric] = {
                "mean": round(float(np.mean(values)), 4),
                "seed_std": round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else 0.0,
            }
        intervals = temporal_seed_bootstrap(
            runs, block_size=block_hours, iterations=bootstrap_iterations, seed=bootstrap_seed
        )
        model_results[model_name] = {
            "seed_runs": scored,
            "mean_test_metrics": mean_metrics,
            "nested_moving_block_bootstrap_95_ci": intervals,
            "number_of_training_seeds": len(runs),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study": "fixed seeds; validation-only threshold choice; held-out results summarized after fitting",
        "dataset": {
            "file": csv_path.name,
            "sha256": dataset_hash,
            "source": "Open-Meteo Historical Weather Archive API",
            "license": "CC BY 4.0",
            "raw_rows": len(raw),
            "raw_time_range": [str(pd.to_datetime(raw["time"]).min()), str(pd.to_datetime(raw["time"]).max())],
        },
        "preprocessing": preprocessing,
        "split_policy": {
            "chronological": True,
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "embargo_hours": 6,
            "threshold_selected_on": "validation only, per model and seed",
            "test_summarized_after_all_fitting": True,
            "split_counts": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
            "sequence_counts": {"train": len(X_train_seq), "validation": len(X_val_seq), "test": len(X_test_seq)},
            "test_time_range": [str(ts_test.min()), str(ts_test.max())],
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "seeds": list(seeds),
        "models": model_results,
        "uncertainty": {
            "method": "nested training-seed resampling and circular moving blocks of paired chronological test labels/probabilities",
            "block_length_hours": block_hours,
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": bootstrap_seed,
            "interval": "percentile 95% interval, conditional on one location, source, time window, and frozen split",
            "limitation": "One chronological test period cannot establish cross-year or cross-location generalization.",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# WeatherGPT — Multi-Seed Temporal Robustness Study",
        "",
        f"Generated UTC: {report['generated_at_utc']}",
        f"Dataset SHA-256: {report['dataset']['sha256']} ({report['dataset']['raw_rows']} raw rows)",
        f"Raw period: {report['dataset']['raw_time_range'][0]} to {report['dataset']['raw_time_range'][1]}",
        f"Seeds: {report['seeds']}",
        f"Device: {report['environment']['device']}; Python {report['environment']['python']}; PyTorch {report['environment']['torch']}",
        f"Chronological split counts with six-hour embargo: {report['split_policy']['split_counts']}",
        f"Test window: {report['split_policy']['test_time_range'][0]} to {report['split_policy']['test_time_range'][1]}",
        "Thresholds were selected using validation predictions only. Test metrics were summarized after all fixed seeds finished.",
        "",
        "Mean and sample standard deviation are across training seeds. Confidence intervals resample seeds and contiguous 168-hour test blocks; they are conditional on this one location and test period.",
        "",
        "| Model | Seed runs | F1 mean ± SD | F1 95% temporal CI | PR-AUC mean ± SD | PR-AUC 95% temporal CI | Brier mean ± SD | Brier 95% temporal CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in report["models"].items():
        mean = result["mean_test_metrics"]
        ci = result["nested_moving_block_bootstrap_95_ci"]
        lines.append(
            f"| {name} | {result['number_of_training_seeds']} | "
            f"{mean['f1']['mean']:.4f} ± {mean['f1']['seed_std']:.4f} | "
            f"[{ci['f1']['lower_95']:.4f}, {ci['f1']['upper_95']:.4f}] | "
            f"{mean['pr_auc']['mean']:.4f} ± {mean['pr_auc']['seed_std']:.4f} | "
            f"[{ci['pr_auc']['lower_95']:.4f}, {ci['pr_auc']['upper_95']:.4f}] | "
            f"{mean['brier_score']['mean']:.4f} ± {mean['brier_score']['seed_std']:.4f} | "
            f"[{ci['brier_score']['lower_95']:.4f}, {ci['brier_score']['upper_95']:.4f}] |"
        )
    lines.extend([
        "",
        "| Model | Seed | Val threshold | Val F1 | Test F1 | Test PR-AUC | Test Brier | Training seconds | Best epoch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, result in report["models"].items():
        for run in result["seed_runs"]:
            metrics = run["test_metrics"]
            lines.append(
                f"| {name} | {run['seed'] if run['seed'] is not None else 'fixed'} | "
                f"{run['threshold']:.3f} | {run['validation_f1']:.4f} | {metrics['f1']:.4f} | "
                f"{metrics['pr_auc']:.4f} | {metrics['brier_score']:.4f} | "
                f"{run['training_seconds']:.3f} | {run['best_epoch'] if run['best_epoch'] is not None else 'n/a'} |"
            )
    lines.extend([
        "",
        "The interval is not an independent-sample binomial interval and does not measure geographic or year-to-year generalization. The historical experiment remains separate from the live forecast endpoint.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--block-hours", type=int, default=168)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261205)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    report = run_multiseed_study(
        args.csv,
        seeds=tuple(args.seeds),
        block_hours=args.block_hours,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
        max_epochs=args.max_epochs,
        torch_threads=args.torch_threads,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote report to {args.output}; dataset SHA-256={report['dataset']['sha256']}")


if __name__ == "__main__":
    main()
