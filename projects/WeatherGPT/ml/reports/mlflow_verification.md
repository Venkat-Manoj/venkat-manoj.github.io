# WeatherGPT — MLflow Experiment Verification Report

- **Generated (UTC):** `2026-12-05T08:16:29.986375+00:00`
- **Tracking Store:** Local FileStore (`projects/WeatherGPT/ml/mlruns`, gitignored)
- **Experiment Name:** `WeatherGPT-Rainfall-Prediction` (`experiment_id: 223511762440683053`)
- **Verified Run Count (queried via `MlflowClient`):** `3` (`FINISHED`)

## Verified Runs

| Run Name | Run ID | Model Family | Test F1 | Test PR-AUC | Test ROC-AUC | Test Brier | Train Time (s) | Artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Logistic_Regression` | `127886c21ddd48d8b3ced58c3fd0914f` | `LogisticRegression` | 0.7818 | 0.8588 | 0.9246 | 0.1105 | 0.0895 | 1 |
| `HistGradientBoosting` | `9aa2fbdd21a444d8ab8157fce0791174` | `HistGradientBoostingClassifier` | 0.7905 | 0.8720 | 0.9330 | 0.1002 | 0.5318 | 1 |
| `PyTorch_LSTM_24h` | `16f7b8234ae14a30ad96bb5f82394075` | `RainfallLSTM` | 0.7982 | 0.8739 | 0.9362 | 0.1184 | 30.3650 | 2 |

## Opening MLflow UI

```powershell
cd projects/WeatherGPT/ml
$env:MLFLOW_ALLOW_FILE_STORE="true"
python -m mlflow ui --backend-store-uri ./mlruns --port 5000
```

> **Windows Host Note:** On this specific Windows machine, launching `mlflow ui` was blocked by Windows Application Control on `sqlalchemy/util/_collections_cy.cp313-win_amd64.pyd`. Tracking and programmatic verification via `MlflowClient` + FileStore succeeded without error.
