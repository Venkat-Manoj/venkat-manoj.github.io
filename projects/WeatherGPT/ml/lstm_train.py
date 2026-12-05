"""PyTorch LSTM training, validation-based early stopping, and held-out test evaluation for 6h rainfall prediction."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate import compute_classification_metrics, select_best_f1_threshold
from features import (
    FEATURE_COLUMNS,
    assert_chronological_no_leakage,
    build_causal_features,
    chronological_split,
)
from preprocess import preprocess_hourly
from train import PersistenceBaseline

DEFAULT_CSV = ML_DIR / "data" / "hyderabad_hourly_2023_2025.csv"
ARTIFACT_PATH = ML_DIR / "artifacts" / "lstm_rain_model.pt"
REPORTS_DIR = ML_DIR / "reports"


def set_reproducible_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file for dataset lineage tracking."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_hourly_sequences(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLUMNS,
    target_col: str = "rain_next_6h",
    *,
    seq_len: int = 24,
    scaled_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build strictly causal contiguous 24h sequence windows within a single chronological split.

    Each window ``i`` spans ``[i - seq_len + 1, ..., i]`` (inclusive of prediction time ``t_i``)
    and predicts ``df.iloc[i][target_col]``. Any window containing a timestamp gap != 1 hour
    is skipped so windows never bridge missing observations.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if len(df) < seq_len:
        raise ValueError(f"Split has {len(df)} rows, fewer than seq_len={seq_len}.")
    missing = [col for col in [*feature_cols, target_col, "time"] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for sequence building: {missing}")

    ordered = df.sort_values("time").reset_index(drop=True)
    times = pd.to_datetime(ordered["time"])
    if not times.is_monotonic_increasing:
        raise ValueError("DataFrame timestamps must be monotonically increasing.")

    if scaled_features is not None:
        if scaled_features.shape != (len(ordered), len(feature_cols)):
            raise ValueError(
                f"scaled_features shape {scaled_features.shape} does not match "
                f"({len(ordered)}, {len(feature_cols)})."
            )
        feat_matrix = np.asarray(scaled_features, dtype=np.float32)
    else:
        feat_matrix = ordered[feature_cols].to_numpy(dtype=np.float32)

    targets = ordered[target_col].to_numpy(dtype=np.float32)
    hour_ns = np.int64(3600 * 10**9)
    time_ns = times.astype("int64").to_numpy()
    expected_span_ns = np.int64((seq_len - 1) * hour_ns)

    windows: list[np.ndarray] = []
    window_targets: list[float] = []
    window_times: list[pd.Timestamp] = []

    for end_idx in range(seq_len - 1, len(ordered)):
        start_idx = end_idx - seq_len + 1
        # Enforce strict 1-hour contiguity across all steps inside the window.
        if (time_ns[end_idx] - time_ns[start_idx]) != expected_span_ns:
            continue
        diffs = np.diff(time_ns[start_idx : end_idx + 1])
        if not np.all(diffs == hour_ns):
            continue
        windows.append(feat_matrix[start_idx : end_idx + 1])
        window_targets.append(float(targets[end_idx]))
        window_times.append(times.iloc[end_idx])

    if not windows:
        raise ValueError("No contiguous hourly sequences could be constructed from input DataFrame.")

    X_seq = np.stack(windows, axis=0).astype(np.float32)
    y_seq = np.asarray(window_targets, dtype=np.float32)
    ts_index = pd.DatetimeIndex(window_times)
    return X_seq, y_seq, ts_index


class RainfallLSTM(nn.Module):
    """Multi-layer LSTM binary classifier over hourly causal weather sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, features), got shape {tuple(x.shape)}")
        output, _ = self.lstm(x)
        last_hidden = self.norm(output[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def compute_full_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute full binary classification metrics including ROC-AUC, Accuracy, and confusion matrix."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    base = compute_classification_metrics(y_true_int, y_prob_arr, threshold=threshold)
    acc = float(accuracy_score(y_true_int, y_pred))
    roc_auc = float(roc_auc_score(y_true_int, y_prob_arr)) if len(np.unique(y_true_int)) > 1 else 0.0
    tn, fp, fn, tp = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": base["threshold"],
        "accuracy": round(acc, 4),
        "precision": base["precision"],
        "recall": base["recall"],
        "f1": base["f1"],
        "roc_auc": round(roc_auc, 4),
        "pr_auc": base["pr_auc"],
        "brier_score": base["brier_score"],
        "expected_calibration_error": base["expected_calibration_error"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_bins": base["calibration_bins"],
        "positive_support": base["positive_support"],
        "total_samples": base["total_samples"],
    }


@torch.no_grad()
def predict_proba_batched(
    model: nn.Module,
    X_seq: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference in eval mode and return calibrated-range sigmoid probabilities."""
    model.eval()
    probs: list[np.ndarray] = []
    tensor_x = torch.from_numpy(np.asarray(X_seq, dtype=np.float32))
    loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
    for (batch_x,) in loader:
        logits = model(batch_x.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_lstm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    max_epochs: int = 40,
    patience: int = 7,
    min_delta: float = 1e-4,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[RainfallLSTM, dict[str, Any]]:
    """Train RainfallLSTM with training-only pos_weight, AdamW, and validation early stopping."""
    set_reproducible_seed(seed)
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    pos_weight_val = n_neg / max(n_pos, 1.0)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=target_device)

    model = RainfallLSTM(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(target_device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=256,
        shuffle=False,
    )

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_pr_auc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    start_time = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_y)
            train_samples += len(batch_y)

        train_loss = train_loss_sum / max(train_samples, 1)

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        val_probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(target_device)
                batch_y = batch_y.to(target_device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss_sum += float(loss.item()) * len(batch_y)
                val_samples += len(batch_y)
                val_probs_list.append(torch.sigmoid(logits).cpu().numpy())

        val_loss = val_loss_sum / max(val_samples, 1)
        val_probs = np.concatenate(val_probs_list, axis=0)
        val_pr_auc = (
            float(average_precision_score(y_val, val_probs))
            if len(np.unique(y_val)) > 1
            else 0.0
        )
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_pr_auc": round(val_pr_auc, 4),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    training_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_state)

    summary = {
        "device": str(target_device),
        "pos_weight": round(pos_weight_val, 4),
        "epochs_executed": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_pr_auc": round(best_val_pr_auc, 4),
        "training_seconds": round(training_seconds, 3),
        "history": history,
    }
    return model, summary


def plot_loss_curves(history: list[dict[str, float]], out_path: Path) -> None:
    """Save training vs. validation weighted BCE loss plot."""
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", markersize=4, label="Train Loss (weighted BCE)")
    ax.plot(epochs, val_losses, marker="s", markersize=4, label="Validation Loss (weighted BCE)")
    best_idx = int(np.argmin(val_losses))
    ax.axvline(epochs[best_idx], color="gray", linestyle="--", linewidth=1.0, label=f"Best epoch ({epochs[best_idx]})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("WeatherGPT PyTorch LSTM — Training vs. Validation Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm_dict: dict[str, int], out_path: Path, title: str = "PyTorch LSTM Test Confusion Matrix") -> None:
    """Save 2x2 confusion matrix heatmap."""
    matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred: No Rain", "Pred: Rain"])
    ax.set_yticks([0, 1], labels=["Actual: No Rain", "Actual: Rain"])
    ax.set_title(title)
    thresh = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix[i, j]}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate_tabular_baselines_aligned(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    aligned_test_times: pd.DatetimeIndex,
    *,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Evaluate existing tabular baselines on the exact same held-out test timestamps as the LSTM."""
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["rain_next_6h"].to_numpy()
    X_val = val_df[FEATURE_COLUMNS].to_numpy()
    y_val = val_df["rain_next_6h"].to_numpy()

    aligned_mask = pd.to_datetime(test_df["time"]).isin(aligned_test_times)
    aligned_test_df = test_df.loc[aligned_mask].reset_index(drop=True)
    X_test_aligned = aligned_test_df[FEATURE_COLUMNS].to_numpy()
    y_test_aligned = aligned_test_df["rain_next_6h"].to_numpy()

    results: dict[str, dict[str, Any]] = {}

    persistence = PersistenceBaseline().fit(train_df)
    th_pers = select_best_f1_threshold(y_val, persistence.predict_proba(val_df)[:, 1])
    results["Persistence Baseline"] = compute_full_metrics(
        y_test_aligned, persistence.predict_proba(aligned_test_df)[:, 1], threshold=th_pers
    )

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
    ])
    logreg.fit(X_train, y_train)
    th_lr = select_best_f1_threshold(y_val, logreg.predict_proba(X_val)[:, 1])
    results["Logistic Regression"] = compute_full_metrics(
        y_test_aligned, logreg.predict_proba(X_test_aligned)[:, 1], threshold=th_lr
    )

    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=30,
        random_state=seed,
    )
    hgb.fit(X_train, y_train)
    th_hgb = select_best_f1_threshold(y_val, hgb.predict_proba(X_val)[:, 1])
    results["HistGradientBoosting"] = compute_full_metrics(
        y_test_aligned, hgb.predict_proba(X_test_aligned)[:, 1], threshold=th_hgb
    )

    return results


def predict_lstm_sequence(
    window_df: pd.DataFrame,
    artifact_path: Path = ARTIFACT_PATH,
) -> dict[str, Any]:
    """Run offline inference on a 24-hour causal feature window using saved LSTM checkpoint."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"LSTM artifact not found at {artifact_path}. Run `python lstm_train.py` first.")
    checkpoint = torch.load(artifact_path, map_location="cpu", weights_only=False)
    feature_cols: list[str] = checkpoint["feature_columns"]
    seq_len: int = int(checkpoint["seq_len"])
    if len(window_df) != seq_len:
        raise ValueError(f"Expected {seq_len} consecutive hourly rows, got {len(window_df)}.")
    missing = [col for col in feature_cols if col not in window_df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)
    raw_mat = window_df[feature_cols].to_numpy(dtype=np.float32)
    scaled_mat = (raw_mat - mean) / scale

    cfg = checkpoint["model_config"]
    model = RainfallLSTM(
        input_size=len(feature_cols),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logit = model(torch.from_numpy(scaled_mat).unsqueeze(0))
        prob = float(torch.sigmoid(logit).item())

    threshold = float(checkpoint["threshold"])
    return {
        "rain_next_6h_probability": round(prob, 4),
        "predicted_rain": prob >= threshold,
        "threshold": threshold,
        "seq_len": seq_len,
        "experimental_notice": "Experimental PyTorch LSTM output; does not replace Open-Meteo live forecasts.",
    }


def run_lstm_experiment(
    csv_path: Path = DEFAULT_CSV,
    *,
    seq_len: int = 24,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    max_epochs: int = 40,
    patience: int = 7,
    seed: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run end-to-end leak-free LSTM training, validation threshold selection, and test evaluation."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Run `python collect_data.py` first.")

    set_reproducible_seed(seed)
    dataset_sha256 = compute_sha256(csv_path)
    raw_df = pd.read_csv(csv_path)
    clean_df, prep_stats = preprocess_hourly(raw_df)
    feat_df = build_causal_features(clean_df)
    train_df, val_df, test_df = chronological_split(feat_df, train_frac=0.70, val_frac=0.15, embargo_hours=6)
    assert_chronological_no_leakage(train_df, val_df, test_df)

    # Fit scaler strictly on training rows.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    X_test_scaled = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))

    # Build sequence windows independently inside each split (zero boundary crossing).
    X_train_seq, y_train_seq, ts_train = build_hourly_sequences(
        train_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_train_scaled
    )
    X_val_seq, y_val_seq, ts_val = build_hourly_sequences(
        val_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_val_scaled
    )
    X_test_seq, y_test_seq, ts_test = build_hourly_sequences(
        test_df, FEATURE_COLUMNS, seq_len=seq_len, scaled_features=X_test_scaled
    )

    if not (ts_train.max() < ts_val.min() < ts_val.max() < ts_test.min()):
        raise AssertionError("Sequence split boundary leakage detected.")

    model, train_summary = train_lstm_model(
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
    )

    device = torch.device(train_summary["device"])
    val_probs = predict_proba_batched(model, X_val_seq, device)
    best_threshold = select_best_f1_threshold(y_val_seq.astype(int), val_probs)
    val_metrics = compute_full_metrics(y_val_seq, val_probs, threshold=best_threshold)

    # Evaluate exactly once on untouched test set.
    test_probs = predict_proba_batched(model, X_test_seq, device)
    lstm_test_metrics = compute_full_metrics(y_test_seq, test_probs, threshold=best_threshold)

    aligned_baselines = evaluate_tabular_baselines_aligned(
        train_df, val_df, test_df, ts_test, seed=seed
    )
    all_models_aligned = {**aligned_baselines, "PyTorch LSTM (24h seq)": lstm_test_metrics}

    model_config = {
        "architecture": "RainfallLSTM",
        "seq_len": seq_len,
        "input_size": len(FEATURE_COLUMNS),
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "loss": "BCEWithLogitsLoss(pos_weight=neg/pos)",
        "pos_weight": train_summary["pos_weight"],
        "seed": seed,
    }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(csv_path.name),
        "dataset_sha256": dataset_sha256,
        "location": "Hyderabad, India (17.3850°N, 78.4867°E)",
        "target": "rain_next_6h (cumulative precipitation > 0.1 mm in next 6 hours)",
        "preprocessing": prep_stats,
        "model_config": model_config,
        "training_summary": train_summary,
        "validation_metrics": val_metrics,
        "splits": {
            "tabular_train_rows": len(train_df),
            "tabular_val_rows": len(val_df),
            "tabular_test_rows": len(test_df),
            "lstm_train_sequences": int(len(X_train_seq)),
            "lstm_train_range": [str(ts_train.min()), str(ts_train.max())],
            "lstm_train_positive_rate": round(float(y_train_seq.mean()), 4),
            "lstm_val_sequences": int(len(X_val_seq)),
            "lstm_val_range": [str(ts_val.min()), str(ts_val.max())],
            "lstm_val_positive_rate": round(float(y_val_seq.mean()), 4),
            "lstm_test_sequences": int(len(X_test_seq)),
            "lstm_test_range": [str(ts_test.min()), str(ts_test.max())],
            "lstm_test_positive_rate": round(float(y_test_seq.mean()), 4),
            "embargo_hours": 6,
        },
        "lstm_test_metrics": lstm_test_metrics,
        "aligned_test_comparison": all_models_aligned,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_used": train_summary["device"],
        },
    }

    if save_artifacts:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.cpu().state_dict(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "feature_columns": FEATURE_COLUMNS,
                "seq_len": seq_len,
                "threshold": best_threshold,
                "model_config": model_config,
                "dataset_sha256": dataset_sha256,
                "trained_at_utc": report["generated_at_utc"],
            },
            ARTIFACT_PATH,
        )

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "lstm_experiment_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

        metrics_rows = []
        for model_name, m in all_models_aligned.items():
            cm = m["confusion_matrix"]
            metrics_rows.append(
                {
                    "model": model_name,
                    "threshold": m["threshold"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "brier_score": m["brier_score"],
                    "ece": m["expected_calibration_error"],
                    "tn": cm["tn"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "tp": cm["tp"],
                    "total_samples": m["total_samples"],
                    "positive_support": m["positive_support"],
                }
            )
        pd.DataFrame(metrics_rows).to_csv(REPORTS_DIR / "lstm_metrics.csv", index=False)

        plot_loss_curves(train_summary["history"], REPORTS_DIR / "lstm_loss_curve.png")
        plot_confusion_matrix(
            lstm_test_metrics["confusion_matrix"],
            REPORTS_DIR / "lstm_confusion_matrix.png",
        )

        cm = lstm_test_metrics["confusion_matrix"]
        md_lines = [
            "# WeatherGPT PyTorch LSTM Experiment Report",
            "",
            f"- **Generated (UTC):** {report['generated_at_utc']}",
            f"- **Dataset:** `{report['dataset']}` (SHA-256: `{dataset_sha256[:16]}...`)",
            f"- **Location:** {report['location']}",
            f"- **Target:** `{report['target']}`",
            f"- **Device / Seed:** `{train_summary['device']}` · seed `{seed}` · PyTorch `{torch.__version__}`",
            "",
            "## Chronological Splits & Sequence Windows (6h Embargo Preserved)",
            "",
            f"- **Train sequences (`seq_len={seq_len}`):** `{report['splits']['lstm_train_sequences']}` ({report['splits']['lstm_train_range'][0]} to {report['splits']['lstm_train_range'][1]}), positive rate `{report['splits']['lstm_train_positive_rate']:.4f}`",
            f"- **Val sequences (`seq_len={seq_len}`):** `{report['splits']['lstm_val_sequences']}` ({report['splits']['lstm_val_range'][0]} to {report['splits']['lstm_val_range'][1]}), positive rate `{report['splits']['lstm_val_positive_rate']:.4f}`",
            f"- **Test sequences (`seq_len={seq_len}`):** `{report['splits']['lstm_test_sequences']}` ({report['splits']['lstm_test_range'][0]} to {report['splits']['lstm_test_range'][1]}), positive rate `{report['splits']['lstm_test_positive_rate']:.4f}`",
            "",
            "## LSTM Architecture & Training Summary",
            "",
            f"- **Architecture:** 2-layer `LSTM(input=20, hidden={hidden_size}, dropout={dropout})` -> `LayerNorm` -> `Linear(64->32->1)`",
            f"- **Loss & Imbalance:** `BCEWithLogitsLoss(pos_weight={train_summary['pos_weight']:.4f})` computed from training split only",
            f"- **Optimizer:** `AdamW(lr={lr}, weight_decay={weight_decay})` + `ReduceLROnPlateau` + gradient norm clip `1.0`",
            f"- **Epochs Run / Best Epoch:** `{train_summary['epochs_executed']}` / `{train_summary['best_epoch']}` (early stopping patience `{patience}`)",
            f"- **Training Time:** `{train_summary['training_seconds']:.2f}s`",
            f"- **Validation-Tuned Threshold (F1):** `{best_threshold:.3f}`",
            "",
            "## Held-Out Test Comparison (Sequence-Aligned Test Targets, n={})".format(
                lstm_test_metrics["total_samples"]
            ),
            "",
            "| Model | Thresh | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, m in all_models_aligned.items():
            md_lines.append(
                f"| {name} | {m['threshold']:.3f} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
                f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
                f"{m['brier_score']:.4f} | {m['expected_calibration_error']:.4f} |"
            )
        md_lines.extend([
            "",
            "## LSTM Confusion Matrix (Held-Out Test)",
            "",
            f"- True Negatives (`TN`): `{cm['tn']}` | False Positives (`FP`): `{cm['fp']}`",
            f"- False Negatives (`FN`): `{cm['fn']}` | True Positives (`TP`): `{cm['tp']}`",
            "",
            "## Visualizations & Artifacts",
            "",
            "- Loss curve: `reports/lstm_loss_curve.png`",
            "- Confusion matrix: `reports/lstm_confusion_matrix.png`",
            "- Metrics CSV: `reports/lstm_metrics.csv`",
            "- Checkpoint: `artifacts/lstm_rain_model.pt`",
        ])
        (REPORTS_DIR / "lstm_experiment_report.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PyTorch LSTM for 6h rainfall prediction.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_lstm_experiment(
        csv_path=args.csv,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
    )
    print(json.dumps(out["aligned_test_comparison"], indent=2))


if __name__ == "__main__":
    main()
