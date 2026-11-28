
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "aqhi_cleaned_long.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

# Load cleaned data
df = pd.read_csv(DATA_FILE)
df["Date"] = pd.to_datetime(df["Date"])

# Select main prediction station
model_df = df[
    df["Station"] == "Central/Western"
].copy()

model_df = model_df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

# Verify chronological grid
expected_grid = pd.MultiIndex.from_product(
    [
        pd.date_range("2025-07-01", "2026-08-31"),
        range(1, 25)
    ],
    names=["Date", "Hour"]
)

actual_grid = pd.MultiIndex.from_frame(
    model_df[["Date", "Hour"]]
)

assert actual_grid.equals(expected_grid), (
    "Date-hour grid is not continuous!"
)

# Sequential hour index
model_df["Time_Index"] = range(len(model_df))

# Calendar features
model_df["Weekday"] = model_df["Date"].dt.dayofweek
model_df["Month"] = model_df["Date"].dt.month

# Lagged AQHI features
model_df["Lag_1"] = model_df["AQHI"].shift(1)
model_df["Lag_24"] = model_df["AQHI"].shift(24)
model_df["Lag_168"] = model_df["AQHI"].shift(168)

# Previous 24-hour rolling mean
model_df["Rolling_Mean_24"] = (
    model_df["AQHI"]
    .shift(1)
    .rolling(window=24, min_periods=24)
    .mean()
)

# Time-based train/test split
model_df["Dataset_Split"] = "Development"

model_df.loc[
    model_df["Date"] >= "2026-07-01",
    "Dataset_Split"
] = "Test"

development = model_df[
    model_df["Dataset_Split"] == "Development"
].copy()

test = model_df[
    model_df["Dataset_Split"] == "Test"
].copy()

# Save model data
model_df.to_csv(
    OUTPUT_DIR / "aqhi_model_full.csv",
    index=False
)

development.to_csv(
    OUTPUT_DIR / "aqhi_development.csv",
    index=False
)

test.to_csv(
    OUTPUT_DIR / "aqhi_test.csv",
    index=False
)

# Summary
print("===== Model Data Preparation =====")
print("Station: Central/Western")
print("Full dataset:", len(model_df))
print("Development:", len(development))
print("Test:", len(test))

print("\nDate ranges:")
print("Development:",
      development["Date"].min(),
      "to",
      development["Date"].max())

print("Test:",
      test["Date"].min(),
      "to",
      test["Date"].max())

print("\nMissing values:")
print(
    model_df[
        ["AQHI", "Lag_1", "Lag_24",
         "Lag_168", "Rolling_Mean_24"]
    ].isna().sum()
)

print("\nAll model data files saved successfully!")
