
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)


# Paths and data
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "part3"

df = pd.read_csv(
    RESULTS / "development_model_ready.csv"
)

df = df.sort_values(
    "Time_Index"
).reset_index(drop=True)


# Month encoding
df["Month_sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["Month_cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)


# Feature definitions
HISTORY = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

MONTH = [
    "Month_sin",
    "Month_cos"
]

GROUPS = {
    "F0_History": HISTORY,
    "F1_History_Hour": HISTORY + ["Hour"],
    "F2_History_Weekday": HISTORY + ["Weekday"],
    "F3_History_Month": HISTORY + MONTH,
    "F4_History_All": (
        HISTORY + ["Hour", "Weekday"] + MONTH
    )
}


# Cross-validation
tscv = TimeSeriesSplit(
    n_splits=4,
    test_size=720
)

MODELS = {
    "Ridge": (
        Ridge(solver="lsqr", max_iter=10000),
        np.logspace(-5, 3, 9)
    ),
    "Lasso": (
        Lasso(max_iter=50000, tol=1e-4),
        np.logspace(-5, 0, 11)
    )
}

results = []


# Ablation experiments
for model_name, (estimator, alphas) in MODELS.items():

    for group_name, features in GROUPS.items():

        print("\n" + "=" * 60)
        print(model_name, "|", group_name)
        print("=" * 60)

        numeric = [
            col for col in features
            if col not in ["Hour", "Weekday"]
        ]

        categorical = [
            col for col in ["Hour", "Weekday"]
            if col in features
        ]

        transformers = [
            (
                "numeric",
                StandardScaler(),
                numeric
            )
        ]

        if categorical:
            transformers.append(
                (
                    "calendar",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    ),
                    categorical
                )
            )

        pipeline = Pipeline([
            (
                "preprocess",
                ColumnTransformer(transformers)
            ),
            (
                "model",
                estimator
            )
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid={
                "model__alpha": alphas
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

        X = df[features]
        y = df["AQHI"]

        search.fit(X, y)

        idx = search.best_index_

        best_alpha = search.best_params_[
            "model__alpha"
        ]

        mae = -search.cv_results_[
            "mean_test_MAE"
        ][idx]

        rmse = -search.cv_results_[
            "mean_test_RMSE"
        ][idx]

        print("Best alpha:", best_alpha)
        print("CV MAE:", round(mae, 6))
        print("CV RMSE:", round(rmse, 6))

        results.append({
            "Model": model_name,
            "Feature_Group": group_name,
            "Best_Alpha": best_alpha,
            "CV_MAE": mae,
            "CV_RMSE": rmse,
            "Samples": len(X),
            "CV_Folds": 4
        })


# Save results
result_df = pd.DataFrame(results)

output_file = (
    RESULTS / "feature_ablation_results.csv"
)

result_df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 60)
print("FEATURE ABLATION RESULTS")
print("=" * 60)

print(
    result_df.to_string(index=False)
)

print("\nSaved:", output_file)
print("Step 7 completed.")
