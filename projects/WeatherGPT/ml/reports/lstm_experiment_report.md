# WeatherGPT PyTorch LSTM Experiment Report

- **Generated (UTC):** 2026-12-05T08:01:06.060418+00:00
- **Dataset:** `hyderabad_hourly_2023_2025.csv` (SHA-256: `12c50ebb951a5417...`)
- **Location:** Hyderabad, India (17.3850°N, 78.4867°E)
- **Target:** `rain_next_6h (cumulative precipitation > 0.1 mm in next 6 hours)`
- **Device / Seed:** `cpu` · seed `42` · PyTorch `2.14.0+cpu`

## Chronological Splits & Sequence Windows (6h Embargo Preserved)

- **Train sequences (`seq_len=24`):** `18369` (2023-01-02 22:00:00 to 2025-02-06 06:00:00), positive rate `0.2470`
- **Val sequences (`seq_len=24`):** `3912` (2025-02-07 12:00:00 to 2025-07-20 11:00:00), positive rate `0.2140`
- **Test sequences (`seq_len=24`):** `3913` (2025-07-21 17:00:00 to 2025-12-31 17:00:00), positive rate `0.3430`

## LSTM Architecture & Training Summary

- **Architecture:** 2-layer `LSTM(input=20, hidden=64, dropout=0.3)` -> `LayerNorm` -> `Linear(64->32->1)`
- **Loss & Imbalance:** `BCEWithLogitsLoss(pos_weight=3.0487)` computed from training split only
- **Optimizer:** `AdamW(lr=0.001, weight_decay=0.0001)` + `ReduceLROnPlateau` + gradient norm clip `1.0`
- **Epochs Run / Best Epoch:** `10` / `3` (early stopping patience `7`)
- **Training Time:** `24.16s`
- **Validation-Tuned Threshold (F1):** `0.600`

## Held-Out Test Comparison (Sequence-Aligned Test Targets, n=3913)

| Model | Thresh | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | 0.150 | 0.7938 | 0.6983 | 0.7019 | 0.7001 | 0.7718 | 0.5924 | 0.1607 | 0.0386 |
| Logistic Regression | 0.350 | 0.8331 | 0.7074 | 0.8756 | 0.7826 | 0.9256 | 0.8595 | 0.1097 | 0.0566 |
| HistGradientBoosting | 0.300 | 0.8375 | 0.7091 | 0.8920 | 0.7901 | 0.9339 | 0.8730 | 0.0993 | 0.0259 |
| PyTorch LSTM (24h seq) | 0.600 | 0.8418 | 0.7096 | 0.9121 | 0.7982 | 0.9362 | 0.8739 | 0.1184 | 0.1705 |

## LSTM Confusion Matrix (Held-Out Test)

- True Negatives (`TN`): `2070` | False Positives (`FP`): `501`
- False Negatives (`FN`): `118` | True Positives (`TP`): `1224`

## Visualizations & Artifacts

- Loss curve: `reports/lstm_loss_curve.png`
- Confusion matrix: `reports/lstm_confusion_matrix.png`
- Metrics CSV: `reports/lstm_metrics.csv`
- Checkpoint: `artifacts/lstm_rain_model.pt`
