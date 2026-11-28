
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load development data and selected parameters

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "part3"

df = pd.read_csv(
    RESULTS / "development_model_ready.csv"
)
df = df.sort_values("Time_Index").reset_index(drop=True)

ablation = pd.read_csv(
    RESULTS / "feature_ablation_results.csv"
)

# Same calendar encoding as previous experiments
df["Month_sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)
df["Month_cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

HISTORY = [
    "Lag_1", "Lag_24", "Lag_168", "Rolling_Mean_24"
]

GROUPS = {
    "F0_History": HISTORY,
    "F1_History_Hour": HISTORY + ["Hour"],
    "F4_History_All": (
        HISTORY
        + ["Hour", "Weekday", "Month_sin", "Month_cos"]
    )
}

tscv = TimeSeriesSplit(n_splits=4, test_size=720)

fold_results = []
prediction_results = []

# Refit selected models on each training fold

for model_name in ["Ridge", "Lasso"]:

    for group_name, features in GROUPS.items():

        matched = ablation.loc[
            (ablation["Model"] == model_name)
            & (ablation["Feature_Group"] == group_name)
        ]

        if len(matched) != 1:
            raise ValueError(
                f"Parameter not found: {model_name}, {group_name}"
            )

        alpha = float(matched["Best_Alpha"].iloc[0])

        numeric = [
            col for col in features
            if col not in ["Hour", "Weekday"]
        ]

        categorical = [
            col for col in ["Hour", "Weekday"]
            if col in features
        ]

        transformers = [
            ("numeric", StandardScaler(), numeric)
        ]

        if categorical:
            transformers.append(
                (
                    "calendar",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical
                )
            )

        X = df[features]
        y = df["AQHI"]

        print("\n" + "=" * 60)
        print(model_name, "|", group_name)
        print("Alpha:", alpha)
        print("=" * 60)

        for fold, (train_idx, val_idx) in enumerate(
            tscv.split(X), start=1
        ):

            if model_name == "Ridge":
                estimator = Ridge(
                    alpha=alpha,
                    solver="lsqr",
                    max_iter=10000
                )
            else:
                estimator = Lasso(
                    alpha=alpha,
                    max_iter=50000,
                    tol=1e-4
                )

            pipeline = Pipeline([
                (
                    "preprocess",
                    ColumnTransformer(transformers)
                ),
                ("model", estimator)
            ])

            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]

            X_val = X.iloc[val_idx]
            y_val = y.iloc[val_idx]

            # Strict chronological ordering
            assert (
                df.iloc[train_idx]["Time_Index"].max()
                < df.iloc[val_idx]["Time_Index"].min()
            )

            pipeline.fit(X_train, y_train)
            predicted = pipeline.predict(X_val)

            actual = y_val.to_numpy()
            abs_error = np.abs(actual - predicted)

            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(
                mean_squared_error(actual, predicted)
            )

            # Error diagnostic for higher AQHI values
            high_mask = actual >= 7
            high_count = int(high_mask.sum())

            high_mae = (
                float(abs_error[high_mask].mean())
                if high_count > 0 else np.nan
            )

            fold_data = df.iloc[val_idx]
            gaps = int(
                fold_data["Time_Index"]
                .diff()
                .dropna()
                .ne(1)
                .sum()
            )

            fold_results.append({
                "Model": model_name,
                "Feature_Group": group_name,
                "Fold": fold,
                "Alpha": alpha,
                "MAE": mae,
                "RMSE": rmse,
                "High_AQHI_Count": high_count,
                "High_AQHI_MAE": high_mae,
                "Time_Gaps": gaps,
                "Validation_Start": fold_data["Date"].iloc[0],
                "Validation_End": fold_data["Date"].iloc[-1]
            })

            for i, original_idx in enumerate(val_idx):
                prediction_results.append({
                    "Model": model_name,
                    "Feature_Group": group_name,
                    "Fold": fold,
                    "Time_Index": df.iloc[original_idx]["Time_Index"],
                    "Date": df.iloc[original_idx]["Date"],
                    "Hour": df.iloc[original_idx]["Hour"],
                    "Actual": actual[i],
                    "Predicted": predicted[i],
                    "Absolute_Error": abs_error[i]
                })

            print(
                f"Fold {fold}: "
                f"MAE={mae:.6f}, "
                f"RMSE={rmse:.6f}, "
                f"AQHI>=7: {high_count}, "
                f"Time gaps: {gaps}"
            )

# Save fold diagnostics and validation predictions

fold_df = pd.DataFrame(fold_results)
pred_df = pd.DataFrame(prediction_results)

fold_file = RESULTS / "model_fold_diagnostics.csv"
pred_file = RESULTS / "model_cv_predictions.csv"

fold_df.to_csv(fold_file, index=False)
pred_df.to_csv(pred_file, index=False)

# Summarize model performance

print("\n" + "=" * 60)
print("MEAN CROSS-VALIDATION PERFORMANCE")
print("=" * 60)

summary = fold_df.groupby(
    ["Model", "Feature_Group"]
)[["MAE", "RMSE"]].mean()

print(summary.round(6).to_string())

# Compare calendar features against History only

print("\n" + "=" * 60)
print("FOLD-LEVEL MAE CHANGE VS HISTORY ONLY")
print("Positive = higher error; Negative = lower error")
print("=" * 60)

for model_name in ["Ridge", "Lasso"]:

    part = fold_df[
        fold_df["Model"] == model_name
    ]

    pivot = part.pivot(
        index="Fold",
        columns="Feature_Group",
        values="MAE"
    )

    comparison = pd.DataFrame({
        "F1_minus_F0": (
            pivot["F1_History_Hour"]
            - pivot["F0_History"]
        ),
        "F4_minus_F0": (
            pivot["F4_History_All"]
            - pivot["F0_History"]
        )
    })

    print(f"\n[{model_name}]")
    print(comparison.round(6).to_string())


print("\nSaved:")
print(fold_file)
print(pred_file)

print("\nStep 8 completed.")
