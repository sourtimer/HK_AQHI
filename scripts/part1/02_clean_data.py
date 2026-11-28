
import pandas as pd
from pathlib import Path

# Set project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read monthly CSV files
csv_files = sorted(RAW_DIR.glob("*.csv"))

if len(csv_files) != 14:
    raise ValueError(f"Expected 14 files, found {len(csv_files)}")

df = pd.concat(
    [pd.read_csv(file, skiprows=7, dtype=str)
     for file in csv_files],
    ignore_index=True
)

print("Original shape:", df.shape)

# Fill missing dates
df["Date"] = df["Date"].ffill()
df["Date"] = pd.to_datetime(df["Date"])

# Remove daily summary rows
df = df[df["Hour"] != "Daily Max"].copy()

# Convert hour labels to integers
df["Hour"] = pd.to_numeric(df["Hour"], errors="raise")

if not df["Hour"].between(1, 24).all():
    raise ValueError("Unexpected hour labels")

# Select the three stations
stations = ["Central/Western", "Central", "Tap Mun"]

df = df[["Date", "Hour"] + stations].copy()

# Check duplicate date-hour combinations
duplicates = df.duplicated(subset=["Date", "Hour"]).sum()

print("Duplicate hourly records:", duplicates)

if duplicates > 0:
    raise ValueError("Duplicate date-hour records detected")

# Convert wide format to long format
df_long = df.melt(
    id_vars=["Date", "Hour"],
    value_vars=stations,
    var_name="Station",
    value_name="AQHI_raw"
)

# Preserve quality flags
raw = df_long["AQHI_raw"].astype("string").str.strip()

df_long["Is_substituted"] = raw.str.contains(
    "*", regex=False, na=False
)

df_long["Is_substituted"] = (
    df_long["Is_substituted"].fillna(False)
)

# Extract numeric AQHI
clean_text = raw.str.replace(
    "*", "", regex=False
)

clean_text = clean_text.replace({
    "10+": "11",
    "-": pd.NA,
    "": pd.NA
})

df_long["AQHI"] = pd.to_numeric(
    clean_text, errors="coerce"
)

# Verify no unexpected values were lost
unexpected = (
    raw.notna()
    & ~raw.isin(["-", "-*", ""])
    & df_long["AQHI"].isna()
)

if unexpected.any():
    print(df_long.loc[unexpected, "AQHI_raw"].unique())
    raise ValueError("Unexpected AQHI values found")

# Sort observations chronologically
df_long = df_long.sort_values(
    ["Date", "Hour", "Station"]
).reset_index(drop=True)

# Save the cleaned long-format dataset
output_file = OUTPUT_DIR / "aqhi_cleaned_long.csv"

df_long.to_csv(output_file, index=False)

# Print cleaning summary
print("\nCleaned dataset shape:")
print(df_long.shape)

print("\nRecords by station:")
print(df_long.groupby("Station").size())

print("\nMissing AQHI by station:")
print(df_long.groupby("Station")["AQHI"]
      .apply(lambda x: x.isna().sum()))

print("\nSubstituted AQHI by station:")
print(df_long.groupby("Station")["Is_substituted"].sum())

print("\nFirst 10 rows:")
print(df_long.head(10))

print("\nSaved to:", output_file)
