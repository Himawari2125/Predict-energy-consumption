
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "datasets/raw/household_power_consumption.txt"
OUTPUT_PATH = PROJECT_ROOT / "datasets/processed/household_power_consumption_cleaned.csv"

numeric_columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

print("=" * 60)
print("IMPROVED DATA CLEANING")
print("=" * 60)

# 1. Load raw data
df = pd.read_csv(
    RAW_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# 2. Convert measurements to numeric
for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 3. Create datetime
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

# 4. Sort and set datetime index
df = df.dropna(subset=["Datetime"])
df = df.sort_values("Datetime").set_index("Datetime")

original_rows = len(df)

# 5. Identify rows with missing measurements
missing = df[numeric_columns].isnull().any(axis=1)

# 6. Identify consecutive missing-data groups
group_ids = missing.ne(missing.shift()).cumsum()

gap_lengths = (
    missing[missing]
    .groupby(group_ids[missing])
    .size()
)

# 7. Select only gaps of 5 minutes or less
small_gap_ids = gap_lengths[gap_lengths <= 5].index

small_gap_rows = (
    missing & group_ids.isin(small_gap_ids)
)

rows_to_interpolate = int(small_gap_rows.sum())

print("\nORIGINAL ROWS:", original_rows)
print("MISSING ROWS:", int(missing.sum()))
print("TOTAL MISSING GAPS:", len(gap_lengths))
print("SHORT-GAP ROWS TO INTERPOLATE:", rows_to_interpolate)

# 8. Calculate time-based interpolated values
interpolated = df[numeric_columns].interpolate(
    method="time",
    limit_direction="both"
)

# 9. Fill only missing rows belonging to short gaps
df.loc[small_gap_rows, numeric_columns] = (
    interpolated.loc[small_gap_rows, numeric_columns]
)

# 10. Remove rows that still have missing measurements
df = df.dropna(subset=numeric_columns)

removed_rows = original_rows - len(df)

# 11. Reset index
df = df.reset_index()

# 12. Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# 13. Final validation
print("\nFINAL DATASET SHAPE:", df.shape)
print("ROWS INTERPOLATED:", rows_to_interpolate)
print("ROWS REMOVED:", removed_rows)
print("REMAINING MISSING VALUES:", df.isnull().sum().sum())
print("DUPLICATE TIMESTAMPS:", df["Datetime"].duplicated().sum())

print("\nSAVED TO:")
print(OUTPUT_PATH)

print("\n" + "=" * 60)
print("IMPROVED CLEANING COMPLETED")
print("=" * 60)
