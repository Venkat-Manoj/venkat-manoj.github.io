"""Unit and integration tests for WeatherGPT PyTorch LSTM sequence building and training pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ML_DIR = Path(__file__).resolve().parents[2] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from features import FEATURE_COLUMNS, build_causal_features, chronological_split
from lstm_train import (
    RainfallLSTM,
    build_hourly_sequences,
    predict_lstm_sequence,
    run_lstm_experiment,
)
from preprocess import preprocess_hourly


def _make_synthetic_hourly_weather(n_hours: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n_hours, freq="h").astype(str),
        "temperature_2m": 26.0 + rng.normal(0, 2.5, n_hours),
        "relative_humidity_2m": np.clip(65.0 + rng.normal(0, 15.0, n_hours), 15, 100),
        "dew_point_2m": 19.0 + rng.normal(0, 1.5, n_hours),
        "surface_pressure": 1011.0 + rng.normal(0, 2.0, n_hours),
        "cloud_cover": np.clip(rng.uniform(0, 100, n_hours), 0, 100),
        "wind_speed_10m": np.clip(rng.uniform(1, 22, n_hours), 0, 50),
        "precipitation": rng.choice([0.0, 0.0, 0.0, 0.4, 1.8], size=n_hours),
    })


def test_sequence_generation_shapes_and_gap_exclusion():
    raw = _make_synthetic_hourly_weather(120)
    clean, _ = preprocess_hourly(raw)
    feats = build_causal_features(clean)

    seq_len = 24
    X_seq, y_seq, ts = build_hourly_sequences(feats, FEATURE_COLUMNS, seq_len=seq_len)
    assert X_seq.ndim == 3
    assert X_seq.shape[1] == seq_len
    assert X_seq.shape[2] == len(FEATURE_COLUMNS)
    assert X_seq.shape[0] == len(feats) - seq_len + 1
    assert y_seq.shape == (X_seq.shape[0],)
    assert len(ts) == X_seq.shape[0]

    # Introduce a 2-hour gap in the middle and verify windows bridging the gap are skipped.
    gapped = feats.drop(index=40).reset_index(drop=True)
    X_gap, _, _ = build_hourly_sequences(gapped, FEATURE_COLUMNS, seq_len=seq_len)
    assert X_gap.shape[0] < X_seq.shape[0] - 1


def test_sequence_chronological_boundaries_never_cross_splits():
    raw = _make_synthetic_hourly_weather(300)
    clean, _ = preprocess_hourly(raw)
    feats = build_causal_features(clean)
    train_df, val_df, test_df = chronological_split(feats, embargo_hours=6)

    X_tr, y_tr, ts_tr = build_hourly_sequences(train_df, FEATURE_COLUMNS, seq_len=24)
    X_va, y_va, ts_va = build_hourly_sequences(val_df, FEATURE_COLUMNS, seq_len=24)
    X_te, y_te, ts_te = build_hourly_sequences(test_df, FEATURE_COLUMNS, seq_len=24)

    assert len(X_tr) > 0 and len(X_va) > 0 and len(X_te) > 0
    # Earliest window in val/test starts at least 23h before ts_va.min() / ts_te.min(),
    # which must still stay strictly after the previous split's latest timestamp + embargo.
    val_earliest_window_start = ts_va.min() - pd.Timedelta(hours=23)
    test_earliest_window_start = ts_te.min() - pd.Timedelta(hours=23)
    assert ts_tr.max() < val_earliest_window_start
    assert ts_va.max() < test_earliest_window_start
    assert (val_earliest_window_start - ts_tr.max()).total_seconds() >= 7 * 3600
    assert (test_earliest_window_start - ts_va.max()).total_seconds() >= 7 * 3600


def test_rainfall_lstm_forward_shape_and_validation_guards():
    model = RainfallLSTM(input_size=len(FEATURE_COLUMNS), hidden_size=16, num_layers=2, dropout=0.1)
    x = torch.randn(5, 24, len(FEATURE_COLUMNS))
    logits = model(x)
    assert logits.shape == (5,)
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError, match="Expected 3D input"):
        model(torch.randn(5, len(FEATURE_COLUMNS)))


def test_end_to_end_lstm_training_and_inference_roundtrip(tmp_path):
    raw = _make_synthetic_hourly_weather(320, seed=19)
    csv_path = tmp_path / "synthetic_weather.csv"
    raw.to_csv(csv_path, index=False)

    # Run a fast 2-epoch pipeline without overwriting production reports/artifacts.
    report = run_lstm_experiment(
        csv_path=csv_path,
        seq_len=24,
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        max_epochs=2,
        patience=2,
        batch_size=32,
        seed=42,
        save_artifacts=False,
    )
    assert report["splits"]["embargo_hours"] == 6
    assert 0.0 <= report["lstm_test_metrics"]["roc_auc"] <= 1.0
    assert 0.0 <= report["lstm_test_metrics"]["pr_auc"] <= 1.0
    assert report["training_summary"]["epochs_executed"] <= 2

    # Save a checkpoint in tmp_path and verify offline inference helper.
    ckpt_path = tmp_path / "test_lstm.pt"
    model = RainfallLSTM(input_size=len(FEATURE_COLUMNS), hidden_size=16, num_layers=1, dropout=0.0)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler_mean": np.zeros(len(FEATURE_COLUMNS), dtype=np.float32).tolist(),
            "scaler_scale": np.ones(len(FEATURE_COLUMNS), dtype=np.float32).tolist(),
            "feature_columns": FEATURE_COLUMNS,
            "seq_len": 24,
            "threshold": 0.5,
            "model_config": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
        },
        ckpt_path,
    )
    clean, _ = preprocess_hourly(raw)
    feats = build_causal_features(clean)
    pred = predict_lstm_sequence(feats.iloc[:24], artifact_path=ckpt_path)
    assert 0.0 <= pred["rain_next_6h_probability"] <= 1.0
    assert isinstance(pred["predicted_rain"], bool)
    assert pred["seq_len"] == 24
