
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths and data

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "results" / "part3" / "development_model_ready.csv"
RESULT_DIR = ROOT / "results" / "part3"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)
df = df.sort_values("Time_Index").reset_index(drop=True)

TARGET = "AQHI"

HISTORY_FEATURES = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

CALENDAR_FEATURES = [
    "Hour",
    "Weekday",
    "Month"
]

FEATURE_GROUPS = {
    "A_History": HISTORY_FEATURES,
    "B_History_Calendar": HISTORY_FEATURES + CALENDAR_FEATURES
}

# Time-series cross-validation

tscv = TimeSeriesSplit(n_splits=5)

# Ridge regularization strength
alpha_grid = [0.01, 0.1, 1, 10, 100, 1000]

summary_rows = []
cv_rows = []

# Train and tune each feature group

for group_name, features in FEATURE_GROUPS.items():

    print("\n" + "=" * 55)
    print("RIDGE REGRESSION:", group_name)
    print("=" * 55)

    X = df[features]
    y = df[TARGET]

    # Numeric features are standardized.
    # Calendar features are treated as categories.
    transformers = [
        (
            "numeric",
            StandardScaler(),
            HISTORY_FEATURES
        )
    ]

    if group_name == "B_History_Calendar":
        transformers.append(
            (
                "calendar",
                OneHotEncoder(handle_unknown="ignore"),
                CALENDAR_FEATURES
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Preprocessing is fitted separately in each CV fold.
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("ridge", Ridge(solver="lsqr", max_iter=10000))
    ])

    # Tune alpha using development data only.
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"ridge__alpha": alpha_grid},
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error"
        },
        refit="MAE",
        cv=tscv,
        n_jobs=1,
        error_score="raise"
    )

    search.fit(X, y)

    best_idx = search.best_index_

    best_alpha = search.best_params_["ridge__alpha"]
    best_mae = -search.cv_results_[
        "mean_test_MAE"
    ][best_idx]
    best_rmse = -search.cv_results_[
        "mean_test_RMSE"
    ][best_idx]

    print("Samples:", len(X))
    print("Selected features:", features)
    print("Best alpha:", best_alpha)
    print("CV MAE:", round(best_mae, 4))
    print("CV RMSE:", round(best_rmse, 4))

    summary_rows.append({
        "Model": "Ridge",
        "Feature_Group": group_name,
        "Best_Alpha": best_alpha,
        "CV_MAE": best_mae,
        "CV_RMSE": best_rmse,
        "Samples": len(X)
    })

    # Save the results for every candidate alpha.
    for i, alpha in enumerate(alpha_grid):
        cv_rows.append({
            "Model": "Ridge",
            "Feature_Group": group_name,
            "Alpha": alpha,
            "CV_MAE": -search.cv_results_[
                "mean_test_MAE"
            ][i],
            "CV_RMSE": -search.cv_results_[
                "mean_test_RMSE"
            ][i]
        })

# Save results

summary_df = pd.DataFrame(summary_rows)
cv_df = pd.DataFrame(cv_rows)

summary_file = RESULT_DIR / "ridge_group_comparison.csv"
cv_file = RESULT_DIR / "ridge_cv_results.csv"

summary_df.to_csv(summary_file, index=False)
cv_df.to_csv(cv_file, index=False)

print("\n" + "=" * 55)
print("RIDGE MODEL COMPARISON")
print("=" * 55)

print(summary_df.to_string(index=False))

print("\nSaved files:")
print(summary_file)
print(cv_file)

print("\nStep 3 completed.")
