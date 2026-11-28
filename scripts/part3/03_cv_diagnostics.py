
from pathlib import Path
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

# Load development modeling data
ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "results" / "part3" / "development_model_ready.csv"

df = pd.read_csv(DATA_FILE)
df = df.sort_values("Time_Index").reset_index(drop=True)

# Same cross-validation as Ridge
tscv = TimeSeriesSplit(n_splits=5)

print("=" * 65)
print("TIME SERIES CROSS-VALIDATION DIAGNOSTICS")
print("=" * 65)

# Inspect each fold
for fold, (train_idx, val_idx) in enumerate(
    tscv.split(df), start=1
):
    train = df.iloc[train_idx]
    val = df.iloc[val_idx]

    train_months = sorted(train["Month"].unique())
    val_months = sorted(val["Month"].unique())

    unseen_months = sorted(
        set(val_months) - set(train_months)
    )

    print(f"\n[Fold {fold}]")
    print(
        "Training:",
        train["Date"].iloc[0],
        "to",
        train["Date"].iloc[-1]
    )
    print("Training samples:", len(train))

    print(
        "Validation:",
        val["Date"].iloc[0],
        "to",
        val["Date"].iloc[-1]
    )
    print("Validation samples:", len(val))

    print("Training months:", train_months)
    print("Validation months:", val_months)
    print("Unseen validation months:", unseen_months)

    print(
        "Chronological order:",
        train["Time_Index"].max()
        < val["Time_Index"].min()
    )

print("\nDiagnostics completed.")
