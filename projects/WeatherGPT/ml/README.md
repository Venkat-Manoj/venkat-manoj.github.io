# WeatherGPT ML Experiment — Short-Term 6-Hour Rainfall Prediction (Tabular + PyTorch LSTM + MLflow)

An isolated, reproducible ML & deep-learning research module evaluating short-term 6-hour rainfall classification (`rain_next_6h`: cumulative precipitation > `0.1 mm` over `(t+1 .. t+6]`) for Hyderabad, India, using strictly causal historical surface weather observations.

---

## 1. Problem Statement

Given hourly surface weather measurements observed up to timestamp `t`, predict whether cumulative rainfall over the next 6 hours `(t+1 .. t+6]` exceeds `0.1 mm`. Because rainfall onset is moderately imbalanced (~25.6% positive overall, ~34.3% in the held-out monsoon/late-2025 test period), models must balance recall and precision without temporal data leakage.

## 2. Dataset Description and Source

- **Source:** Open-Meteo Historical Weather Archive API (CC BY 4.0) for Hyderabad (`17.3850°N, 78.4867°E`), downloaded via `collect_data.py`.
- **File:** `data/hyderabad_hourly_2023_2025.csv` (SHA-256: `12c50ebb951a54171f1e476e130b5422a6690574889bfba7e91a2e9dc10b7feb`).
- **Raw / Cleaned Rows:** `26,304` raw hourly rows (`2023-01-01` to `2025-12-31`) -> `26,298` after target horizon trimming (`0` missing cells before causal fill) -> `26,275` rows after 24h rolling/lag feature warm-up (`0` non-1h gaps).
- **Target:** `rain_next_6h` (`1` if sum of precipitation over `t+1..t+6` > `0.1 mm`, else `0`).

## 3. Architecture

- **Tabular Pipeline (`train.py`, `preprocess.py`, `features.py`, `evaluate.py`):**
  - `PersistenceBaseline`: predicts empirical training probability conditioned on `precip_roll_6h > 0.1 mm`.
  - `LogisticRegression`: `StandardScaler` + L2 logistic regression (`C=1.0, max_iter=1000`).
  - `HistGradientBoostingClassifier`: `max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=30`.
- **Deep Learning Sequence Pipeline (`lstm_train.py`):**
  - `RainfallLSTM`: 2-layer `nn.LSTM(input_size=20, hidden_size=64, num_layers=2, dropout=0.3, batch_first=True)` -> `LayerNorm(64)` -> `Dropout(0.3)` -> `Linear(64 -> 32)` -> `ReLU` -> `Dropout(0.2)` -> `Linear(32 -> 1)` logit.
  - Consumes contiguous 24-hour causal windows `(batch, 24, 20)` ending at prediction time `t`.
- **Experiment Tracking (`mlflow_tracking.py`):**
  - Logs parameters, split ranges, dataset SHA-256, epoch-level curves, validation/test metrics, serialized models, and evaluation reports to local MLflow (`WeatherGPT-Rainfall-Prediction`).

## 4. Methodology

- **Strictly Causal Feature Engineering (`20` features):** Surface observations at `<= t` (`temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `dewpoint_depression_c`, `surface_pressure`, `cloud_cover`, `wind_speed_10m`, `precipitation`), lags/rolling sums (`precip_lag_1h`, `precip_roll_3h/6h/24h`, `cloud_roll_6h`), 3h deltas (`humidity_change_3h`, `pressure_change_3h`, `temp_change_3h`), and cyclic time encodings (`hour_sin/cos`, `month_sin/cos`).
- **Leak-Free Scaling & Imbalance Handling:** `StandardScaler` is fit **only** on the training split. Class imbalance in the LSTM is handled via training-only `BCEWithLogitsLoss(pos_weight=3.0487)` (`n_neg / n_pos` in training sequences).
- **Optimization & Early Stopping:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, gradient norm clipping (`1.0`), early stopping on validation loss (`patience=7`, `max_epochs=40`), restoring the best validation-loss checkpoint (`epoch 3` out of `10` executed).
- **Threshold Selection & Single Test Evaluation:** Probability threshold maximizing F1 is selected on the **validation split only** (`select_best_f1_threshold`), and the final model is evaluated **once** on the untouched chronological test set.

## 5. Train / Validation / Test Strategy

- **Chronological 70% / 15% / 15% Split with 6-Hour Embargo (`embargo_hours=6`):**
  - **Tabular Train / Val / Test:** `18,392` / `3,935` / `3,936` rows.
  - **LSTM 24h Sequences (built independently within each split; zero boundary crossing):**
    - Train: `18,369` windows (`2023-01-02 22:00:00` to `2025-02-06 06:00:00`, positive rate `0.2470`)
    - Validation: `3,912` windows (`2025-02-07 12:00:00` to `2025-07-20 11:00:00`, positive rate `0.2140`)
    - Test: `3,913` windows (`2025-07-21 17:00:00` to `2025-12-31 17:00:00`, positive rate `0.3430`)

## 6. Reproduction Commands

From `projects/WeatherGPT/ml`:

```bash
pip install -r requirements.txt
python collect_data.py
python train.py
python lstm_train.py
python mlflow_tracking.py
python evaluate_multiseed.py --seeds 7 21 42 87 133
python search_lstm_hyperparameters.py
# Run only after reviewing and freezing the validation-selected configuration:
python evaluate_selected_config_once.py
```

The six-candidate LSTM search varies hidden size, layer count, dropout, learning rate and batch size. It selects by validation F1, with ties resolved by higher validation PR-AUC, fewer trainable parameters, then canonical configuration JSON. Thresholds and scaling are fitted from training/validation only. The script does not score or report held-out test samples. See `reports/lstm_hyperparameter_search.md` for all candidates and `reports/lstm_hyperparameter_search.json` for full provenance.

After the configuration was frozen, the separate held-out evaluator ran once with the validation-selected threshold. The selected configuration was hidden size 96, two layers, dropout 0.2, learning rate 0.001, batch size 64; validation F1 was 0.6925. The single held-out run returned F1 0.8018, PR-AUC 0.8625, Brier 0.1173, ECE 0.1377 over 3,913 sequences (1,342 positives). A lock file prevents accidental second scoring from the same output path. This period was already used in earlier baseline and multi-seed experiments, so this is a post-tuning pilot result, not a fresh independent holdout or a generalization guarantee. Results and confusion matrix are in `reports/lstm_selected_config_test_once.md` and `.json`.

Run the focused search/one-time guard checks with `python -m pytest tests -v` from the `ml` directory. The study data was fetched from the [Open-Meteo Historical Weather Archive](https://open-meteo.com/en/docs/historical-weather-api), whose API data is available under [CC BY 4.0](https://open-meteo.com/en/license); the raw CSV used for this run was kept in a temporary directory and removed after evaluation.

### Run Automated Tests

From `projects/WeatherGPT/backend`:

```bash
pytest -v
```

### Open MLflow UI

From `projects/WeatherGPT/ml` (Windows PowerShell):

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
python -m mlflow ui --backend-store-uri ./mlruns --port 5000
```

## 7. Evaluation Metrics

- Classification: Accuracy, Precision, Recall, F1 (at validation-tuned threshold), ROC-AUC, PR-AUC, Confusion Matrix (`TN, FP, FN, TP`).
- Calibration: Brier Score and Expected Calibration Error (ECE, 5 uniform bins).

## 8. Actual Results

### Sequence-Aligned Held-Out Test Comparison (`n = 3,913`, positive support `= 1,342`)

| Model | Val Thresh | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | 0.150 | 0.7938 | 0.6983 | 0.7019 | 0.7001 | 0.7718 | 0.5924 | 0.1607 | 0.0386 |
| Logistic Regression | 0.350 | 0.8331 | 0.7074 | 0.8756 | 0.7826 | 0.9256 | 0.8595 | 0.1097 | 0.0566 |
| HistGradientBoosting | 0.300 | 0.8375 | 0.7091 | 0.8920 | 0.7901 | 0.9339 | 0.8730 | **0.0993** | **0.0259** |
| **PyTorch LSTM (24h seq)** | **0.600** | **0.8418** | **0.7096** | **0.9121** | **0.7982** | **0.9362** | **0.8739** | 0.1184 | 0.1705 |

- **Full-split tabular report (`n = 3,936`, `reports/experiment_report.json`):** HistGradientBoosting F1 `0.7905`, Precision `0.7089`, Recall `0.8932`, PR-AUC `0.8720`, Brier `0.1002`; Logistic Regression F1 `0.7818`, Precision `0.7067`, Recall `0.8748`, PR-AUC `0.8588`.
- **LSTM Confusion Matrix (held-out test):** `TN=2070, FP=501, FN=118, TP=1224`.
- **LSTM Training Runtime:** `24.16s` (`10` epochs run, best validation loss at epoch `3`) on CPU (`seed=42`).
- **MLflow Verification (`reports/mlflow_verification.json`):** Experiment `WeatherGPT-Rainfall-Prediction` (`id=223511762440683053`), `3` verified `FINISHED` runs (`Logistic_Regression`, `HistGradientBoosting`, `PyTorch_LSTM_24h`).

These three verified MLflow records are one per listed model family. The five-seed robustness study below is a separate experiment summary; its seed-level results are reported in `reports/multiseed_robustness.json` and `.md`. Do not interpret the three MLflow records as ten individually logged seed fits.

### Five-Seed Temporal Robustness Study

We ran seeds `7, 21, 42, 87, 133` on the same fixed chronological split. Each
model's F1 threshold was selected from validation predictions only. Held-out test
metrics were summarized after all runs finished. The reported 95% intervals use
nested resampling over seeds and circular moving blocks of 168 consecutive test
hours (`1,000` iterations; bootstrap seed `20261205`). They are conditional on
this single Hyderabad test window and do not establish generalization across years
or locations.

| Model | F1 mean ± seed SD | F1 95% block CI | PR-AUC mean ± seed SD | PR-AUC 95% block CI | Brier mean ± seed SD | Brier 95% block CI |
|---|---:|---:|---:|---:|---:|---:|
| Persistence baseline | 0.7001 ± 0.0000 | [0.6083, 0.7675] | 0.5924 ± 0.0000 | [0.4741, 0.6794] | 0.1607 ± 0.0000 | [0.1166, 0.2056] |
| Logistic Regression | 0.7826 ± 0.0000 | [0.7555, 0.8034] | 0.8595 ± 0.0000 | [0.8299, 0.8793] | 0.1097 ± 0.0000 | [0.0961, 0.1233] |
| HistGradientBoosting | 0.7928 ± 0.0045 | [0.7682, 0.8141] | 0.8721 ± 0.0022 | [0.8468, 0.8894] | 0.0993 ± 0.0004 | [0.0870, 0.1113] |
| PyTorch LSTM (24h sequence) | 0.7966 ± 0.0066 | [0.7705, 0.8177] | 0.8603 ± 0.0089 | [0.8317, 0.8811] | 0.1173 ± 0.0059 | [0.1017, 0.1332] |

LSTM has the highest mean F1; HistGradientBoosting has higher mean PR-AUC and
lower Brier score. The F1 intervals overlap, so these results do not establish a
clear winner. Full per-seed results and intervals are in
`reports/multiseed_robustness.json` and `reports/multiseed_robustness.md`.
The raw archive CSV was downloaded into a temporary directory for this experiment
and deleted afterward. Its checksum matched the stored baseline report.

## 9. Limitations

- **Calibration shift under `pos_weight`:** Training the LSTM with `pos_weight=3.0487` improves recall (`0.9121`) and F1 (`0.7982`), but shifts raw predicted probabilities upward, worsening Brier (`0.1184`) and ECE (`0.1705`) relative to `HistGradientBoosting` (`Brier=0.0993`, `ECE=0.0259`). Post-hoc temperature/Platt scaling on validation logits would be needed before using raw LSTM probabilities as calibrated risk estimates.
- **Single-city reanalysis data:** Trained solely on Hyderabad ERA5-derived Open-Meteo archive data without radar or upper-air soundings; does not replace live NWP forecasts.

## 10. Hardware and Package Versions

- **OS / CPU:** `Windows-11-10.0.26300-SP0` · 16 logical CPU cores · CUDA available: `False` (`cpu`)
- **Packages:** Python `3.13.13`, PyTorch `2.14.0+cpu`, MLflow `3.18.0`, scikit-learn `1.9.1`, pandas `2.3.3`, numpy `2.5.2`, matplotlib `3.11.2`, joblib `1.6.0`
