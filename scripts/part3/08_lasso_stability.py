
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Paths
ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results" / "part3"

df = pd.read_csv(
    RESULT_DIR / "development_model_ready.csv"
)
df = df.sort_values("Time_Index").reset_index(drop=True)

# Same feature encoding as previous Lasso experiment
df["Month_sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)
df["Month_cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

HISTORY = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

CYCLICAL = ["Month_sin", "Month_cos"]
CATEGORICAL = ["Hour", "Weekday"]
FEATURES = HISTORY + CATEGORICAL + CYCLICAL

X = df[FEATURES]
y = df["AQHI"]

# Retrieve the selected alpha
summary = pd.read_csv(
    RESULT_DIR / "lasso_summary.csv"
)

alpha = float(
    summary.loc[
        summary["Feature_Group"] == "B_History_Calendar",
        "Best_Alpha"
    ].iloc[0]
)

print("=" * 65)
print("LASSO FEATURE SELECTION STABILITY")
print("=" * 65)
print("Alpha:", alpha)

# Same cross-validation settings
tscv = TimeSeriesSplit(
    n_splits=4,
    test_size=720
)

selection_records = []

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(X), start=1
):

    preprocessor = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            HISTORY + CYCLICAL
        ),
        (
            "calendar",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL
        )
    ])

    model = Pipeline([
        ("preprocess", preprocessor),
        ("lasso", Lasso(
            alpha=alpha,
            max_iter=50000,
            tol=1e-4
        ))
    ])

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    mae = mean_absolute_error(y_val, predictions)

    feature_names = (
        model.named_steps["preprocess"]
        .get_feature_names_out()
    )

    coefficients = model.named_steps["lasso"].coef_

    selected_count = 0

    for name, coef in zip(feature_names, coefficients):
        selected = bool(abs(coef) > 1e-6)

        if selected:
            selected_count += 1

        selection_records.append({
            "Fold": fold,
            "Feature": name,
            "Coefficient": float(coef),
            "Selected": selected
        })

    print(f"\n[Fold {fold}]")
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Validation MAE:", round(mae, 6))
    print(
        "Selected features:",
        selected_count,
        "/",
        len(feature_names)
    )

# Feature selection frequency
detail_df = pd.DataFrame(selection_records)

stability_df = detail_df.groupby(
    "Feature"
).agg(
    Times_Selected=("Selected", "sum"),
    Folds=("Selected", "count")
).reset_index()

stability_df["Selection_Rate"] = (
    stability_df["Times_Selected"]
    / stability_df["Folds"]
)

stability_df = stability_df.sort_values(
    ["Times_Selected", "Feature"],
    ascending=[False, True]
)

print("\n" + "=" * 65)
print("FEATURE SELECTION FREQUENCY")
print("=" * 65)

print(
    stability_df[
        ["Feature", "Times_Selected", "Selection_Rate"]
    ].to_string(index=False)
)

# Save results
detail_df.to_csv(
    RESULT_DIR / "lasso_stability_detail.csv",
    index=False
)

stability_df.to_csv(
    RESULT_DIR / "lasso_stability_summary.csv",
    index=False
)

print("\nStep 5.1 completed.")
