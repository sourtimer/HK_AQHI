
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "results" / "part3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load development data only
df = pd.read_csv(DATA_DIR / "aqhi_development.csv")

# Define the target
TARGET = "AQHI"

# Group A: Historical AQHI
HISTORY_FEATURES = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

# Group B: Historical AQHI + calendar features
CALENDAR_FEATURES = [
    "Hour",
    "Weekday",
    "Month"
]

ALL_FEATURES = HISTORY_FEATURES + CALENDAR_FEATURES

# Validate required columns
required = [
    "Date",
    "Time_Index",
    TARGET
] + ALL_FEATURES

missing_columns = [
    col for col in required
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Ensure chronological ordering
df = df.sort_values("Time_Index").reset_index(drop=True)

if not df["Time_Index"].is_monotonic_increasing:
    raise ValueError("Time order is incorrect.")

# Select common complete rows
complete_mask = df[
    [TARGET] + ALL_FEATURES
].notna().all(axis=1)

model_df = df.loc[complete_mask, required].copy()

# Check calendar feature ranges
assert model_df["Hour"].between(1, 24).all()
assert model_df["Weekday"].between(0, 6).all()
assert model_df["Month"].between(1, 12).all()

# Save the modeling dataset
output_file = OUTPUT_DIR / "development_model_ready.csv"
model_df.to_csv(output_file, index=False)

# Print results
print("=" * 55)
print("FEATURE ENGINEERING - STEP 2")
print("=" * 55)

print("\nOriginal development rows:", len(df))
print("Complete modeling rows:", len(model_df))
print("Excluded rows:", len(df) - len(model_df))

print("\n[GROUP A: HISTORY ONLY]")
print(HISTORY_FEATURES)

print("\n[GROUP B: HISTORY + CALENDAR]")
print(ALL_FEATURES)

print("\n[CALENDAR CATEGORIES]")
for col in CALENDAR_FEATURES:
    values = sorted(model_df[col].unique())
    print(f"{col}: {values}")

print("\n[HISTORICAL FEATURE CORRELATIONS]")
print(
    model_df[[TARGET] + HISTORY_FEATURES]
    .corr()
    .round(3)
)

print("\n[OUTPUT]")
print(output_file)
print("Shape:", model_df.shape)

print("\nStep 2 data preparation completed.")
