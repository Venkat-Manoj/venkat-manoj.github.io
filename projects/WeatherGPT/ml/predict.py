"""Offline inference helper for the experimental 6-hour rainfall classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import numpy as np

ML_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = ML_DIR / "artifacts" / "rain_model.joblib"


def predict_rain_probability(feature_row: dict[str, float], artifact_path: Path = DEFAULT_ARTIFACT) -> dict[str, Any]:
    """Return experimental 6-hour rainfall probability from causal weather features."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {artifact_path}. Run `python train.py` first.")
    bundle = joblib.load(artifact_path)
    columns = bundle["feature_columns"]
    missing = [col for col in columns if col not in feature_row]
    if missing:
        raise ValueError(f"Missing required feature keys: {missing}")
    vector = np.array([[float(feature_row[col]) for col in columns]], dtype=float)
    prob = float(bundle["model"].predict_proba(vector)[0, 1])
    threshold = float(bundle.get("threshold", 0.5))
    return {
        "rain_next_6h_probability": round(prob, 4),
        "predicted_rain": prob >= threshold,
        "threshold": threshold,
        "experimental_notice": "Experimental single-city ML model output; does not replace Open-Meteo live forecasts.",
    }
