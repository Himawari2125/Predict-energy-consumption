
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "household_power_consumption.txt"
)

print("=" * 60)
print("MISSING DATA GAP ANALYSIS")
print("=" * 60)

df = pd.read_csv(
    RAW_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

numeric_columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

# Identify rows with at least one missing measurement
missing = df[numeric_columns].isnull().any(axis=1)

# Identify consecutive missing-data groups
groups = missing.ne(missing.shift()).cumsum()

# Calculate lengths of missing groups
gap_lengths = (
    missing[missing]
    .groupby(groups[missing])
    .size()
)

print("\nTOTAL MISSING ROWS:", int(missing.sum()))
print("NUMBER OF MISSING GAPS:", len(gap_lengths))

print("\nGAP LENGTH STATISTICS (MINUTES):")
print(gap_lengths.describe())

print("\n10 LARGEST MISSING GAPS:")
print(gap_lengths.nlargest(10))

print("\nMISSING AT START:", bool(missing.iloc[0]))
print("MISSING AT END:", bool(missing.iloc[-1]))

print("\n" + "=" * 60)
print("GAP ANALYSIS COMPLETED")
print("=" * 60)
