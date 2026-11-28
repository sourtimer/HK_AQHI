
import pandas as pd
from pathlib import Path

# Set project paths

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "aqhi_cleaned_long.csv"
)

RESULTS_DIR = BASE_DIR / "results" / "part1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print("===== Basic Information =====")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Validate date range

print("\n===== Date Range Validation =====")

start_date = pd.Timestamp("2025-07-01")
end_date = pd.Timestamp("2026-08-31")

expected_dates = pd.date_range(
    start=start_date,
    end=end_date,
    freq="D"
)

actual_dates = pd.DatetimeIndex(
    df["Date"].dropna().unique()
)

missing_dates = expected_dates.difference(actual_dates)
extra_dates = actual_dates.difference(expected_dates)

print("Expected days:", len(expected_dates))
print("Actual days:", len(actual_dates))
print("Missing days:", len(missing_dates))
print("Unexpected days:", len(extra_dates))

# Validate hourly records

print("\n===== Hourly Record Validation =====")

stations = ["Central", "Central/Western", "Tap Mun"]

expected_hours = set(range(1, 25))

daily_checks = []

for station in stations:

    station_df = df[df["Station"] == station]

    for date, group in station_df.groupby("Date"):

        actual_hours = set(group["Hour"])

        missing_hours = expected_hours - actual_hours
        extra_hours = actual_hours - expected_hours

        duplicate_hours = group.duplicated(
            subset=["Hour"]
        ).sum()

        daily_checks.append({
            "Station": station,
            "Date": date,
            "Record_Count": len(group),
            "Missing_Hours": len(missing_hours),
            "Extra_Hours": len(extra_hours),
            "Duplicate_Hours": duplicate_hours
        })

daily_checks = pd.DataFrame(daily_checks)

invalid_days = daily_checks[
    (daily_checks["Record_Count"] != 24)
    | (daily_checks["Missing_Hours"] > 0)
    | (daily_checks["Extra_Hours"] > 0)
    | (daily_checks["Duplicate_Hours"] > 0)
]

print("Station-days checked:", len(daily_checks))
print("Invalid station-days:", len(invalid_days))

# Check records by station

print("\n===== Station Record Counts =====")

expected_records = len(expected_dates) * 24

station_counts = df.groupby("Station").size()

print(station_counts)
print("Expected records per station:", expected_records)

station_counts_valid = (
    set(df["Station"].dropna().unique()) == set(stations)
    and station_counts.eq(expected_records).all()
)

# Check missing AQHI

print("\n===== Missing AQHI =====")

missing_summary = df.groupby("Station")["AQHI"].agg(
    Total="size",
    Valid="count"
)

missing_summary["Missing"] = (
    missing_summary["Total"] - missing_summary["Valid"]
)

missing_summary["Missing_Rate_Pct"] = (
    missing_summary["Missing"]
    / missing_summary["Total"]
    * 100
).round(3)

print(missing_summary)

# Check AQHI values and quality flags

print("\n===== AQHI Value Validation =====")

valid_values = df["AQHI"].dropna()

invalid_aqhi = valid_values[
    ~valid_values.isin(range(1, 12))
]

print("Invalid AQHI values:", len(invalid_aqhi))

flag_values = (
    df["Is_substituted"]
    .astype(str)
    .str.lower()
)

invalid_flags = ~flag_values.isin(["true", "false"])

print("Invalid quality flags:", invalid_flags.sum())

# Validate chronological ordering

print("\n===== Chronological Order =====")

sorted_df = df.sort_values(
    ["Date", "Hour", "Station"]
).reset_index(drop=True)

original_df = df.reset_index(drop=True)

is_sorted = original_df[
    ["Date", "Hour", "Station"]
].equals(
    sorted_df[["Date", "Hour", "Station"]]
)

print("Data sorted chronologically:", is_sorted)

# Save validation reports

daily_checks.to_csv(
    RESULTS_DIR / "daily_hour_validation.csv",
    index=False
)

missing_summary.to_csv(
    RESULTS_DIR / "validated_missing_summary.csv"
)

if not invalid_days.empty:
    invalid_days.to_csv(
        RESULTS_DIR / "invalid_station_days.csv",
        index=False
    )

# Final validation summary

print("\n===== Final Validation Summary =====")

checks = {
    "Date range": (
        len(missing_dates) == 0
        and len(extra_dates) == 0
        and len(actual_dates) == len(expected_dates)
    ),
    "Hourly coverage": len(invalid_days) == 0,
    "Station record counts": station_counts_valid,
    "AQHI values": len(invalid_aqhi) == 0,
    "Quality flags": invalid_flags.sum() == 0,
    "Chronological order": is_sorted
}

for name, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    print(f"{name}: {status}")

if all(checks.values()):
    print("\nAll structural validation checks PASSED!")
else:
    print("\nSome validation checks FAILED. Review results.")

print("\nNote: Hour labels 1-24 are preserved.")
print("Timestamp convention still requires confirmation.")
print("No missing AQHI values were imputed.")

print("\nValidation reports saved to:", RESULTS_DIR)
