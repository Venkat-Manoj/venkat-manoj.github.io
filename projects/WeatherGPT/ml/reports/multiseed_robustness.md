# WeatherGPT — Multi-Seed Temporal Robustness Study

Generated UTC: 2026-12-05T13:22:11.517736+00:00
Dataset SHA-256: 12c50ebb951a54171f1e476e130b5422a6690574889bfba7e91a2e9dc10b7feb (26304 raw rows)
Raw period: 2023-01-01 00:00:00 to 2025-12-31 23:00:00
Seeds: [7, 21, 42, 87, 133]
Device: cpu; Python 3.13.13; PyTorch 2.14.0+cpu
Chronological split counts with six-hour embargo: {'train': 18392, 'validation': 3935, 'test': 3936}
Test window: 2025-07-21 17:00:00 to 2025-12-31 17:00:00
Thresholds were selected using validation predictions only. Test metrics were summarized after all fixed seeds finished.

Mean and sample standard deviation are across training seeds. Confidence intervals resample seeds and contiguous 168-hour test blocks; they are conditional on this one location and test period.

| Model | Seed runs | F1 mean ± SD | F1 95% temporal CI | PR-AUC mean ± SD | PR-AUC 95% temporal CI | Brier mean ± SD | Brier 95% temporal CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | 1 | 0.7001 ± 0.0000 | [0.6083, 0.7675] | 0.5924 ± 0.0000 | [0.4741, 0.6794] | 0.1607 ± 0.0000 | [0.1166, 0.2056] |
| Logistic Regression | 5 | 0.7826 ± 0.0000 | [0.7555, 0.8034] | 0.8595 ± 0.0000 | [0.8299, 0.8793] | 0.1097 ± 0.0000 | [0.0961, 0.1233] |
| HistGradientBoosting | 5 | 0.7928 ± 0.0045 | [0.7682, 0.8141] | 0.8721 ± 0.0022 | [0.8468, 0.8894] | 0.0993 ± 0.0004 | [0.0870, 0.1113] |
| PyTorch LSTM (24h seq) | 5 | 0.7966 ± 0.0066 | [0.7705, 0.8177] | 0.8603 ± 0.0089 | [0.8317, 0.8811] | 0.1173 ± 0.0059 | [0.1017, 0.1332] |

| Model | Seed | Val threshold | Val F1 | Test F1 | Test PR-AUC | Test Brier | Training seconds | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | fixed | 0.150 | 0.5617 | 0.7001 | 0.5924 | 0.1607 | 0.000 | n/a |
| Logistic Regression | 7 | 0.350 | 0.6636 | 0.7826 | 0.8595 | 0.1097 | 0.082 | n/a |
| Logistic Regression | 21 | 0.350 | 0.6636 | 0.7826 | 0.8595 | 0.1097 | 0.072 | n/a |
| Logistic Regression | 42 | 0.350 | 0.6636 | 0.7826 | 0.8595 | 0.1097 | 0.069 | n/a |
| Logistic Regression | 87 | 0.350 | 0.6636 | 0.7826 | 0.8595 | 0.1097 | 0.076 | n/a |
| Logistic Regression | 133 | 0.350 | 0.6636 | 0.7826 | 0.8595 | 0.1097 | 0.098 | n/a |
| HistGradientBoosting | 7 | 0.300 | 0.6919 | 0.7979 | 0.8731 | 0.0993 | 0.431 | n/a |
| HistGradientBoosting | 21 | 0.300 | 0.6831 | 0.7880 | 0.8698 | 0.0996 | 0.428 | n/a |
| HistGradientBoosting | 42 | 0.300 | 0.6830 | 0.7901 | 0.8730 | 0.0993 | 0.424 | n/a |
| HistGradientBoosting | 87 | 0.300 | 0.6934 | 0.7909 | 0.8697 | 0.0996 | 0.405 | n/a |
| HistGradientBoosting | 133 | 0.350 | 0.6779 | 0.7973 | 0.8747 | 0.0987 | 0.586 | n/a |
| PyTorch LSTM (24h seq) | 7 | 0.550 | 0.6651 | 0.7903 | 0.8584 | 0.1235 | 31.465 | 2 |
| PyTorch LSTM (24h seq) | 21 | 0.600 | 0.6604 | 0.7912 | 0.8512 | 0.1221 | 27.528 | 1 |
| PyTorch LSTM (24h seq) | 42 | 0.600 | 0.6670 | 0.7982 | 0.8739 | 0.1184 | 34.631 | 3 |
| PyTorch LSTM (24h seq) | 87 | 0.500 | 0.6538 | 0.7966 | 0.8544 | 0.1126 | 37.666 | 3 |
| PyTorch LSTM (24h seq) | 133 | 0.600 | 0.6646 | 0.8067 | 0.8636 | 0.1100 | 39.179 | 3 |

The interval is not an independent-sample binomial interval and does not measure geographic or year-to-year generalization. The historical experiment remains separate from the live forecast endpoint.
