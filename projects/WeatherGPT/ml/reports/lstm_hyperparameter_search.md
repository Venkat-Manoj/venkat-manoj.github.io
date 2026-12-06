# WeatherGPT LSTM Hyperparameter Search

Dataset SHA-256: `12c50ebb951a54171f1e476e130b5422a6690574889bfba7e91a2e9dc10b7feb`; rows: 26304
Train/validation rows: 18392 / 3935; sequences: 18369 / 3912.

The search used six predeclared configurations, seed 42, a 12-epoch ceiling and validation-loss early stopping. It fitted scaling on training data only, selected each candidate's F1 threshold on validation predictions, and did not score or report the held-out test split.

| Hidden | Layers | Dropout | Learning rate | Batch | Val threshold | Val F1 | Val PR-AUC | Val Brier | Epochs | Train seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0.10 | 0.001 | 128 | 0.60 | 0.6747 | 0.6710 | 0.1264 | 4 | 47.22 |
| 32 | 2 | 0.30 | 0.001 | 128 | 0.60 | 0.6589 | 0.6467 | 0.1240 | 4 | 67.05 |
| 64 | 1 | 0.10 | 0.0005 | 128 | 0.65 | 0.6709 | 0.6809 | 0.1271 | 4 | 68.48 |
| 64 | 2 | 0.30 | 0.001 | 128 | 0.60 | 0.6670 | 0.7064 | 0.1379 | 6 | 208.49 |
| 64 | 2 | 0.30 | 0.0005 | 64 | 0.65 | 0.6537 | 0.6725 | 0.1239 | 4 | 160.09 |
| 96 | 2 | 0.20 | 0.001 | 64 | 0.60 | 0.6925 | 0.7278 | 0.1230 | 5 | 305.74 |

Selected by the registered rule: `{"batch_size": 64, "dropout": 0.2, "hidden_size": 96, "lr": 0.001, "num_layers": 2}`.
Selected validation metrics: threshold 0.60, F1 0.6925, PR-AUC 0.7278, Brier 0.1230.

This is validation performance on one temporal window, not an unbiased generalization estimate. See `lstm_selected_config_test_once.json` for the separate one-time held-out evaluation.
