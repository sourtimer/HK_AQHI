import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

# Raw data
DATA_DIR = BASE_DIR / "data" / "raw"

# Monthly files
csv_files = sorted(DATA_DIR.glob("*.csv"))

print(f"Number of CSV files: {len(csv_files)}")

# CSV loading
df_list = []

for file in csv_files:
    temp_df = pd.read_csv(
        file,
        skiprows=7,
        dtype=str
    )

    df_list.append(temp_df)

    print(f"Loaded: {file.name}")

if not df_list:
    raise FileNotFoundError("No CSV files found.")

df = pd.concat(df_list, ignore_index=True)

# Data overview
print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())
