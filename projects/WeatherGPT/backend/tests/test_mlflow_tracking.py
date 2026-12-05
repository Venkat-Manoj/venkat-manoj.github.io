"""Tests for WeatherGPT local MLflow experiment tracking."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[2] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mlflow_tracking import EXPERIMENT_NAME, run_weathergpt_mlflow_tracking


def test_weathergpt_mlflow_tracking_logs_all_three_models(tmp_path):
    rng = np.random.default_rng(11)
    n_hours = 300
    csv_path = tmp_path / "weather.csv"
    pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n_hours, freq="h").astype(str),
        "temperature_2m": 25.0 + rng.normal(0, 2.0, n_hours),
        "relative_humidity_2m": np.clip(65.0 + rng.normal(0, 12.0, n_hours), 15, 100),
        "dew_point_2m": 19.0 + rng.normal(0, 1.5, n_hours),
        "surface_pressure": 1011.0 + rng.normal(0, 2.0, n_hours),
        "cloud_cover": np.clip(rng.uniform(0, 100, n_hours), 0, 100),
        "wind_speed_10m": np.clip(rng.uniform(1, 20, n_hours), 0, 50),
        "precipitation": rng.choice([0.0, 0.0, 0.0, 0.4, 1.5], size=n_hours),
    }).to_csv(csv_path, index=False)

    tracking_dir = tmp_path / "mlruns"
    artifact_dir = tmp_path / "mlartifacts"
    reports_dir = tmp_path / "reports"

    summary = run_weathergpt_mlflow_tracking(
        csv_path=csv_path,
        tracking_dir=tracking_dir,
        artifact_dir=artifact_dir,
        reports_dir=reports_dir,
        seed=42,
        seq_len=24,
        max_epochs=2,
        patience=2,
    )
    assert summary["verified_run_count"] == 3
    assert summary["experiment_name"] == EXPERIMENT_NAME
    families = {r["model_family"] for r in summary["runs"]}
    assert families == {"LogisticRegression", "HistGradientBoostingClassifier", "RainfallLSTM"}

    client = MlflowClient(tracking_uri=summary["tracking_uri"])
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert exp is not None
    assert len(client.search_runs([exp.experiment_id])) == 3
    assert (reports_dir / "mlflow_verification.json").exists()
