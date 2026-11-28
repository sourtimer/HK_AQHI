
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "results" / "part3" / "development_model_ready.csv"
RESULT_DIR = ROOT / "results" / "part3"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load development data

df = pd.read_csv(DATA_FILE)
df = df.sort_values("Time_Index").reset_index(drop=True)

# Month cyclical encoding
df["Month_sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["Month_cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

HISTORY_FEATURES = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

CALENDAR_FEATURES = ["Hour", "Weekday"]
CYCLICAL_FEATURES = ["Month_sin", "Month_cos"]

FEATURE_GROUPS = {
    "A_History": HISTORY_FEATURES,
    "B_History_Calendar": (
        HISTORY_FEATURES
        + CALENDAR_FEATURES
        + CYCLICAL_FEATURES
    )
}

# Cross-validation and parameters

tscv = TimeSeriesSplit(
    n_splits=4,
    test_size=720
)

# Lasso and Ridge alpha values are not directly
# comparable because their objectives differ.
alpha_grid = np.logspace(-5, 0, 11)

summary_rows = []
cv_rows = []
coefficient_rows = []

# Train Lasso models

for group_name, features in FEATURE_GROUPS.items():

    print("\n" + "=" * 60)
    print("LASSO REGRESSION:", group_name)
    print("=" * 60)

    X = df[features]
    y = df["AQHI"]

    numeric_features = HISTORY_FEATURES.copy()

    transformers = []

    if group_name == "B_History_Calendar":
        numeric_features += CYCLICAL_FEATURES

    transformers.append(
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    )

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

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("lasso", Lasso(
            max_iter=50000,
            tol=1e-4
        ))
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "lasso__alpha": alpha_grid
        },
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
    best_alpha = search.best_params_["lasso__alpha"]

    best_mae = -search.cv_results_[
        "mean_test_MAE"
    ][best_idx]

    best_rmse = -search.cv_results_[
        "mean_test_RMSE"
    ][best_idx]

    # Coefficients from the model refitted
    # on all development data
    best_pipeline = search.best_estimator_

    fitted_preprocessor = best_pipeline.named_steps[
        "preprocess"
    ]

    fitted_lasso = best_pipeline.named_steps[
        "lasso"
    ]

    feature_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    coefficients = fitted_lasso.coef_

    # Small numerical values are treated as zero
    selected_mask = np.abs(coefficients) > 1e-6

    selected_count = int(selected_mask.sum())
    total_count = len(coefficients)

    print("Samples:", len(X))
    print("Best alpha:", best_alpha)
    print("CV MAE:", round(best_mae, 6))
    print("CV RMSE:", round(best_rmse, 6))
    print(
        "Selected encoded features:",
        selected_count,
        "/",
        total_count
    )

    summary_rows.append({
        "Model": "Lasso",
        "Feature_Group": group_name,
        "Best_Alpha": best_alpha,
        "CV_MAE": best_mae,
        "CV_RMSE": best_rmse,
        "Selected_Features": selected_count,
        "Total_Features": total_count,
        "Samples": len(X),
        "CV_Folds": 4
    })

    # Save coefficients for feature analysis
    for name, coef in zip(
        feature_names,
        coefficients
    ):
        coefficient_rows.append({
            "Model": "Lasso",
            "Feature_Group": group_name,
            "Feature": name,
            "Coefficient": coef,
            "Selected": abs(coef) > 1e-6
        })

    # Save CV results for every alpha
    for i, alpha in enumerate(alpha_grid):

        row = {
            "Model": "Lasso",
            "Feature_Group": group_name,
            "Alpha": alpha,
            "CV_MAE": -search.cv_results_[
                "mean_test_MAE"
            ][i],
            "CV_RMSE": -search.cv_results_[
                "mean_test_RMSE"
            ][i]
        }

        # Keep individual fold scores
        for fold in range(4):
            row[f"Fold_{fold+1}_MAE"] = (
                -search.cv_results_[
                    f"split{fold}_test_MAE"
                ][i]
            )

        cv_rows.append(row)

# Save results

summary_df = pd.DataFrame(summary_rows)
cv_df = pd.DataFrame(cv_rows)
coef_df = pd.DataFrame(coefficient_rows)

summary_file = (
    RESULT_DIR / "lasso_summary.csv"
)

cv_file = (
    RESULT_DIR / "lasso_cv_results.csv"
)

coef_file = (
    RESULT_DIR / "lasso_coefficients.csv"
)

summary_df.to_csv(summary_file, index=False)
cv_df.to_csv(cv_file, index=False)
coef_df.to_csv(coef_file, index=False)

print("\n" + "=" * 60)
print("LASSO MODEL COMPARISON")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nSaved files:")
print(summary_file)
print(cv_file)
print(coef_file)

print("\nStep 4 completed.")
