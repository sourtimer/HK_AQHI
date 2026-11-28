
import pandas as pd
from pathlib import Path

# Set project paths
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "aqhi_cleaned_long.csv"
RESULTS_DIR = BASE_DIR / "results" / "part1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print("Dataset shape:", df.shape)

# Descriptive statistics by station
station_stats = df.groupby("Station")["AQHI"].agg(
    Count="count",
    Mean="mean",
    Median="median",
    Std="std",
    Min="min",
    Max="max"
)

station_stats = station_stats.round(3)

print("\nDescriptive statistics by station:")
print(station_stats)

# Missing value statistics
missing_stats = df.groupby("Station")["AQHI"].agg(
    Total="size",
    Valid="count"
)

missing_stats["Missing"] = (
    missing_stats["Total"] - missing_stats["Valid"]
)

missing_stats["Missing_Rate_Pct"] = (
    missing_stats["Missing"]
    / missing_stats["Total"]
    * 100
).round(3)

print("\nMissing value statistics:")
print(missing_stats)

# AQHI frequency distribution
aqhi_frequency = pd.crosstab(
    df["AQHI"],
    df["Station"]
)

print("\nAQHI frequency distribution:")
print(aqhi_frequency)

# Save results
station_stats.to_csv(
    RESULTS_DIR / "station_descriptive_stats.csv"
)

missing_stats.to_csv(
    RESULTS_DIR / "missing_value_summary.csv"
)

aqhi_frequency.to_csv(
    RESULTS_DIR / "aqhi_frequency.csv"
)

print("\nAll statistical results saved successfully!")
