
import pandas as pd
from pathlib import Path

DATA_PATH = Path("datasets/household_power_consumption.txt")

print("=" * 60)
print("MISSING DATA PATTERN ANALYSIS")
print("=" * 60)

missing_timestamps = []
total_rows = 0

for chunk in pd.read_csv(
    DATA_PATH,
    sep=";",
    usecols=["Date", "Time", "Global_active_power"],
    na_values=["?"],
    chunksize=200_000
):
    total_rows += len(chunk)

    missing = chunk[chunk["Global_active_power"].isna()]

    if not missing.empty:
        timestamps = pd.to_datetime(
            missing["Date"] + " " + missing["Time"],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        missing_timestamps.extend(timestamps.dropna().tolist())

# Sort missing timestamps
missing_timestamps = sorted(missing_timestamps)

# Convert to a pandas Series
missing_series = pd.Series(missing_timestamps)

# Calculate gaps between consecutive missing readings
time_differences = missing_series.diff()

# A new missing-data group starts when the gap is greater than one minute
new_group = time_differences.isna() | (
    time_differences > pd.Timedelta(minutes=1)
)

group_ids = new_group.cumsum()

# Calculate consecutive missing-reading groups
groups = (
    pd.DataFrame({
        "timestamp": missing_series,
        "group": group_ids
    })
    .groupby("group")["timestamp"]
    .agg(["min", "max", "count"])
)

print("\n1. TOTAL MISSING READINGS")
print(len(missing_timestamps))

print("\n2. NUMBER OF CONTINUOUS MISSING-DATA GROUPS")
print(len(groups))

print("\n3. LONGEST MISSING-DATA GAP")
print(groups["count"].max(), "minutes")

print("\n4. MISSING-DATA GROUP SIZE SUMMARY")
print(groups["count"].describe())

print("\n5. FIRST 10 MISSING-DATA GROUPS")
print(groups.head(10).to_string())

print("\n6. LARGEST 10 MISSING-DATA GROUPS")
print(groups.sort_values("count", ascending=False).head(10).to_string())

print("\n" + "=" * 60)
print("MISSING DATA ANALYSIS COMPLETED")
print("=" * 60)
