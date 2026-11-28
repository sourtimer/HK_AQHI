
from pathlib import Path
import pandas as pd
import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

# Load datasets
full = pd.read_csv(DATA_DIR / "aqhi_model_full.csv")
dev = pd.read_csv(DATA_DIR / "aqhi_development.csv")
test = pd.read_csv(DATA_DIR / "aqhi_test.csv")

print("=" * 55)
print("AQHI DATA AUDIT - MEMBER 3")
print("=" * 55)

# Basic information
for name, df in [
    ("FULL", full),
    ("DEVELOPMENT", dev),
    ("TEST", test)
]:
    print(f"\n[{name}]")
    print("Shape:", df.shape)
    print("Date:", df["Date"].min(), "to", df["Date"].max())
    print("Stations:", df["Station"].unique())
    print("Hour values:", sorted(df["Hour"].unique()))

# Missing values
features = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

target = "AQHI"

for name, df in [
    ("DEVELOPMENT", dev),
    ("TEST", test)
]:
    print(f"\n[{name}] Missing values")
    print(df[[target] + features].isna().sum())

    complete = df[[target] + features].notna().all(axis=1)
    print("Complete modeling rows:", complete.sum())

# Check time order
print("\n[TIME ORDER]")
print(
    "Full Time_Index continuous:",
    full["Time_Index"].diff().dropna().eq(1).all()
)

# Verify lag features
print("\n[LAG VALIDATION]")

expected = {
    "Lag_1": full["AQHI"].shift(1),
    "Lag_24": full["AQHI"].shift(24),
    "Lag_168": full["AQHI"].shift(168),
    "Rolling_Mean_24": (
        full["AQHI"]
        .shift(1)
        .rolling(24, min_periods=24)
        .mean()
    )
}

for col, expected_values in expected.items():
    valid = np.isclose(
        full[col].to_numpy(dtype=float),
        expected_values.to_numpy(dtype=float),
        equal_nan=True
    )

    print(f"{col}: ", "PASS" if valid.all() else "CHECK")

# Split validation
print("\n[SPLIT VALIDATION]")
print(
    "Development split:",
    (dev["Dataset_Split"] == "Development").all()
)
print(
    "Test split:",
    (test["Dataset_Split"] == "Test").all()
)

print("\nAudit completed.")
