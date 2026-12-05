"""Preprocessing and leak-free target construction for short-term rainfall prediction."""
from __future__ import annotations

from typing import Any
import pandas as pd

REQUIRED_COLUMNS = [
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]


def preprocess_hourly(
    raw_df: pd.DataFrame,
    *,
    horizon_hours: int = 6,
    rain_threshold_mm: float = 0.1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sort chronologically, handle missing values causally, and compute future 6h rain label."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required weather columns: {missing_cols}")

    df = raw_df[REQUIRED_COLUMNS].copy()
    initial_rows = len(df)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    # Numeric coercion and causal-only bounded forward fill (max 3 hours from past observations; never bfill).
    numeric_cols = [c for c in REQUIRED_COLUMNS if c != "time"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before_ffill = int(df[numeric_cols].isna().sum().sum())
    df[numeric_cols] = df[numeric_cols].ffill(limit=3)
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    # Target: cumulative precipitation strictly in the future window (t+1 .. t+horizon_hours].
    future_precip = sum(df["precipitation"].shift(-step) for step in range(1, horizon_hours + 1))
    df["future_precip_6h_mm"] = future_precip
    df = df.dropna(subset=["future_precip_6h_mm"]).reset_index(drop=True)
    df["rain_next_6h"] = (df["future_precip_6h_mm"] > rain_threshold_mm).astype(int)

    stats = {
        "initial_rows": initial_rows,
        "rows_after_cleaning": len(df),
        "dropped_rows": initial_rows - len(df),
        "missing_cells_before_causal_ffill": missing_before_ffill,
        "horizon_hours": horizon_hours,
        "rain_threshold_mm": rain_threshold_mm,
        "positive_rate": round(float(df["rain_next_6h"].mean()), 4) if len(df) else 0.0,
    }
    return df, stats
