# HK_AQHI

Understanding and Predicting Hourly Air Quality Health Index in Hong Kong

DSC5001 — Statistical Machine Learning I, Team McDonald’s

Yuxuan Zhang · Yihan Liu · Yibin Gao · Jingqi Sun · Ningze Xia

## About the project

We study hourly AQHI at Central, Central/Western and Tap Mun from July 2025 to August 2026. We use Central/Western for one-hour-ahead prediction and compare persistence, ordinary least squares (OLS), Ridge, Lasso and periodic cubic splines.

## How to run

Python 3.13 is recommended (the project was tested with Python 3.13.5). From the project directory, create a virtual environment and install the dependencies.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

If a compatible environment is already active, run `python -m pip install -r requirements.txt` followed by `python run_all.py`.

The raw CSVs are included. `run_all.py` runs all five parts, regenerates the outputs and runs the tests. Existing generated outputs are replaced. Use the pinned dependencies when loading the saved models.

## Project structure

```text
HK_AQHI/
├── data/
│   ├── raw/          # Original monthly CSV files
│   └── processed/    # Cleaned data and model datasets
├── scripts/
│   ├── part1/        # Data preparation and EDA
│   ├── part2/        # Persistence and OLS
│   ├── part3/        # Ridge, Lasso and feature selection
│   ├── part4/        # Periodic splines
│   └── part5/        # Test evaluation and sensitivity analysis
├── results/          # Results by part
├── figures/          # Plots by part
├── models/           # Fitted Ridge, Lasso and spline models
├── tests/
├── requirements.txt
└── run_all.py
```

## Data and methods

| Period | Hourly records | Complete records |
|---|---:|---:|
| Development (Jul 2025–Jun 2026) | 8,760 | 8,486 |
| Test (Jul–Aug 2026) | 1,488 | 1,450 |

The models use AQHI lags of 1, 24 and 168 hours and the mean over the previous 24 hours. Calendar features include reporting hour, weekday and cyclical month. Lags are calculated before incomplete rows are removed. Missing values are not imputed, `10+` is coded as 11, and substituted readings are flagged. The original hour labels (1–24) are retained.

We use four expanding-window validation folds with 720 complete records per fold. MAE is used for parameter selection; both MAE and RMSE are reported. The preliminary five-fold Ridge experiment is not used in the final comparison. All 11 model configurations are evaluated on the same 1,450 test records. Forecasts use only information available before the target hour, including earlier observed AQHI values. No parameters are tuned on the test set.

## Main results

Central had the highest mean AQHI (3.406), followed by Central/Western (3.213) and Tap Mun (2.931). All three stations showed an afternoon rise and reached their highest monthly mean in January 2026.

The full-calendar Lasso retained 13 of 37 encoded features, including hours 11–17. Both spline models selected four knots.

### Independent test results

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence | **0.1228** | 0.3732 |
| OLS (history) | 0.1622 | 0.3659 |
| OLS (history + calendar) | 0.1821 | **0.3539** |
| Ridge F0 | 0.1622 | 0.3659 |
| Ridge F1 | 0.1778 | 0.3569 |
| Ridge F4 | 0.1775 | 0.3562 |
| Lasso F0 | 0.1622 | 0.3659 |
| Lasso F1 | 0.1633 | 0.3604 |
| Lasso F4 | 0.1614 | 0.3600 |
| Spline (history + hour) | 0.1824 | 0.3579 |
| Spline (history + calendar) | 0.1816 | 0.3574 |

F0 uses history only, F1 adds hour, and F4 adds all calendar features.

AQHI remained unchanged in 88.3% of the test records. Persistence had the lowest MAE, while calendar OLS had the lowest RMSE. Neither spline outperformed calendar OLS on RMSE. These rankings remained the same when `10+` was coded as 10 and when flagged targets or flagged historical readings were excluded. Sensitivity models were refitted on the corresponding development samples with fixed settings.

![Independent test results](figures/part5/01_team_test_metrics.png)

The full metrics and predictions are in `results/part5/`. The study covers a limited period and prediction is tested at only one station. Calendar patterns should not be interpreted as causal effects.

## Checks

The complete pipeline ran successfully, including eight model reload checks and seven automated tests. The original data and model evaluation results were reproduced in the integrated environment.

## Data source

Hong Kong Environmental Protection Department: [Past Record of Air Quality Health Index (English Version)](https://data.gov.hk/en-data/dataset/hk-epd-airteam-past-record-of-air-quality-health-index-en). The original data remain subject to the provider's terms.
