"""Causal feature engineering and chronological train/val/test splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "dewpoint_depression_c",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "precip_lag_1h",
    "precip_roll_3h",
    "precip_roll_6h",
    "precip_roll_24h",
    "humidity_change_3h",
    "pressure_change_3h",
    "temp_change_3h",
    "cloud_roll_6h",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal features using only observations at <= prediction time t."""
    out = df.copy().sort_values("time").reset_index(drop=True)

    out["dewpoint_depression_c"] = out["temperature_2m"] - out["dew_point_2m"]
    out["precip_lag_1h"] = out["precipitation"].shift(1)
    out["precip_roll_3h"] = out["precipitation"].rolling(window=3, min_periods=3).sum()
    out["precip_roll_6h"] = out["precipitation"].rolling(window=6, min_periods=6).sum()
    out["precip_roll_24h"] = out["precipitation"].rolling(window=24, min_periods=24).sum()
    out["humidity_change_3h"] = out["relative_humidity_2m"] - out["relative_humidity_2m"].shift(3)
    out["pressure_change_3h"] = out["surface_pressure"] - out["surface_pressure"].shift(3)
    out["temp_change_3h"] = out["temperature_2m"] - out["temperature_2m"].shift(3)
    out["cloud_roll_6h"] = out["cloud_cover"].rolling(window=6, min_periods=6).mean()

    hours = out["time"].dt.hour
    months = out["time"].dt.month
    out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * months / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * months / 12.0)

    out = out.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return out


def chronological_split(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo_hours: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically with an embargo gap matching the 6h prediction horizon."""
    ordered = df.sort_values("time").reset_index(drop=True)
    n = len(ordered)
    if n < 50:
        raise ValueError("Dataset too small for chronological 3-way split with embargo.")
    train_end = int(n * train_frac)
    val_start = train_end + embargo_hours
    val_end = int(n * (train_frac + val_frac))
    test_start = val_end + embargo_hours

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[val_start:val_end].copy()
    test_df = ordered.iloc[test_start:].copy()
    assert_chronological_no_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


def assert_chronological_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Verify strict chronological separation and zero index overlap."""
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits are empty.")
    if not (train_df["time"].max() < val_df["time"].min() < val_df["time"].max() < test_df["time"].min()):
        raise AssertionError("Chronological ordering violation detected across splits.")
    if set(train_df.index) & set(val_df.index) or set(val_df.index) & set(test_df.index):
        raise AssertionError("Index overlap detected across splits.")
