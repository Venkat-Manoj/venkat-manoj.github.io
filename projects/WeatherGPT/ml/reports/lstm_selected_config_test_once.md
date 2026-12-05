# WeatherGPT — One-Time Held-Out Evaluation After Tuning

Dataset SHA-256: `12c50ebb951a54171f1e476e130b5422a6690574889bfba7e91a2e9dc10b7feb`
Test window: 2025-07-21 17:00:00 to 2025-12-31 17:00:00 (3913 contiguous 24-hour sequences; positive support 1342).
Validation-selected configuration: `{"batch_size": 64, "dropout": 0.2, "hidden_size": 96, "lr": 0.001, "num_layers": 2}`; validation F1 0.6925; validation-selected threshold 0.60.

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8528 | 0.7449 | 0.8681 | 0.8018 | 0.9294 | 0.8625 | 0.1173 | 0.1377 |

Confusion matrix: TN 2172, FP 399, FN 177, TP 1165; held-out scoring calls: 1.

One location and one held-out period; not a generalization guarantee. The earlier baseline and multi-seed studies already used this same historical test period.
