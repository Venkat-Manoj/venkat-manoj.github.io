# WeatherGPT ML Experiment — Short-Term 6-Hour Rainfall Prediction

- **Generated (UTC):** 2026-12-04T12:01:56.900350+00:00
- **Source Data:** Open-Meteo Historical Weather Archive (`hyderabad_hourly_2023_2025.csv`, Hyderabad, India (17.3850°N, 78.4867°E))
- **Target:** `rain_next_6h (cumulative precipitation > 0.1 mm in next 6 hours)`
- **Chronological Splits (6h embargo between splits):**
  - Train: `18392` rows (2023-01-01 23:00:00 to 2025-02-06 06:00:00)
  - Val: `3935` rows (2025-02-06 13:00:00 to 2025-07-20 11:00:00)
  - Test: `3936` rows (2025-07-20 18:00:00 to 2025-12-31 17:00:00), positive rate `0.3450`

## Held-Out Test Set Results

| Model | Threshold (Val F1) | Precision | Recall | F1 | PR-AUC | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | 0.150 | 0.6974 | 0.7010 | 0.6992 | 0.5921 | 0.1620 | 0.0391 |
| Logistic Regression | 0.350 | 0.7067 | 0.8748 | 0.7818 | 0.8588 | 0.1105 | 0.0552 |
| HistGradientBoosting | 0.300 | 0.7089 | 0.8932 | 0.7905 | 0.8720 | 0.1002 | 0.0257 |

## Limitations & Scope

- Trained on single-location (Hyderabad) historical ERA5-derived archive data from Open-Meteo; models do not generalize without retraining to other climate zones.
- Single-station surface features lack synoptic pressure fields, upper-air sounding, and Doppler radar data used by operational NWP models.
- This experimental module is kept strictly separate from WeatherGPT's live Open-Meteo forecast endpoint and does not replace operational forecasts.
