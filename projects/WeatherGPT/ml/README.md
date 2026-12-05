# WeatherGPT ML Experiment — Short-Term 6-Hour Rainfall Probability

An optional, standalone ML research module evaluating short-term rainfall probability prediction (`rain_next_6h`: cumulative rainfall > `0.1 mm` over the next 6 hours) using strictly causal historical surface features.

## Pipeline Files

- `collect_data.py`: Downloads historical hourly weather observations from the **Open-Meteo Historical Weather Archive API** (CC BY 4.0) for Hyderabad (`17.3850°N, 78.4867°E`, `2023-01-01` to `2025-12-31`).
- `preprocess.py`: Sorts timestamps chronologically, applies bounded causal-only forward-fill (`ffill(limit=3)`, never backward-fill), and builds the future 6h binary target.
- `features.py`: Computes strictly causal lag/rolling features (`precip_lag_1h`, `precip_roll_3h/6h/24h`, 3h humidity/pressure/temp deltas, dewpoint depression, cyclic hour/month features) and enforces a chronological `70% / 15% / 15%` split with a 6-hour embargo gap (`assert_chronological_no_leakage`).
- `train.py`: Trains and evaluates **Persistence Baseline**, **Logistic Regression**, and **HistGradientBoostingClassifier** on the held-out chronological test set.
- `evaluate.py`: Computes Precision, Recall, F1 (at validation-tuned threshold), PR-AUC, Brier Score, and Expected Calibration Error (ECE).
- `predict.py`: Standalone CLI/module inference helper over saved `joblib` artifacts (isolated from the live WeatherGPT forecast endpoint).

## Reproduce Experiment

From `projects/WeatherGPT/ml`:

```bash
pip install scikit-learn pandas numpy joblib requests
python collect_data.py
python train.py
```

Outputs are saved to `reports/experiment_report.json` and `reports/experiment_report.md`.
