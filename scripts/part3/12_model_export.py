
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Paths
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "part3"
MODELS = ROOT / "models" / "part3"
MODELS.mkdir(parents=True, exist_ok=True)

# Development data only
df = pd.read_csv(
    RESULTS / "development_model_ready.csv"
)
df = df.sort_values("Time_Index").reset_index(drop=True)

df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

HISTORY = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

FEATURE_GROUPS = {
    "F0_History": HISTORY,
    "F1_History_Hour": HISTORY + ["Hour"],
    "F4_History_All": (
        HISTORY + ["Hour", "Weekday", "Month_sin", "Month_cos"]
    )
}

ablation = pd.read_csv(
    RESULTS / "feature_ablation_results.csv"
)

records = []

# Fit final models on all development samples
for model_name in ["Ridge", "Lasso"]:
    for group_name, features in FEATURE_GROUPS.items():

        match = ablation[
            (ablation["Model"] == model_name)
            & (ablation["Feature_Group"] == group_name)
        ]

        if len(match) != 1:
            raise ValueError(
                f"Missing parameter: {model_name} / {group_name}"
            )

        alpha = float(match["Best_Alpha"].iloc[0])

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

        pipeline.fit(df[features], df["AQHI"])

        filename = (
            f"{model_name.lower()}_{group_name.lower()}.joblib"
        )
        filepath = MODELS / filename

        joblib.dump(pipeline, filepath)

        records.append({
            "Model": model_name,
            "Feature_Group": group_name,
            "Alpha": alpha,
            "Training_Samples": len(df),
            "Training_Start": df["Date"].iloc[0],
            "Training_End": df["Date"].iloc[-1],
            "Features": ", ".join(features),
            "Model_File": filename
        })

        print(
            f"Saved: {filename} "
            f"(alpha={alpha:.6g})"
        )

# Save model manifest
manifest = pd.DataFrame(records)

manifest.to_csv(
    MODELS / "model_manifest.csv",
    index=False
)

print("\n" + "=" * 60)
print("MODEL EXPORT COMPLETED")
print("=" * 60)

print("Models saved:", len(records))
print("Training samples:", len(df))
print("Independent test data used: NO")
print("Output:", MODELS)
