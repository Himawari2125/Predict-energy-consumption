
import pandas as pd
from pathlib import Path

DATA_PATH = Path("datasets/processed/household_power_hourly.csv")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["datetime"],
    index_col="datetime"
)

print("=" * 60)
print("HOURLY TIMESTAMP CONTINUITY CHECK")
print("=" * 60)

# Difference between consecutive timestamps
time_gaps = df.index.to_series().diff().dropna()

# Count normal and abnormal intervals
normal_hours = (time_gaps == pd.Timedelta(hours=1)).sum()
missing_intervals = (time_gaps > pd.Timedelta(hours=1)).sum()

print("\n1. TOTAL HOURLY RECORDS:", len(df))
print("2. NORMAL ONE-HOUR INTERVALS:", normal_hours)
print("3. GAPS BETWEEN RECORDS:", missing_intervals)

print("\n4. GAP DURATION SUMMARY")

gap_durations = time_gaps[time_gaps > pd.Timedelta(hours=1)]

if not gap_durations.empty:
    print(gap_durations.value_counts().head(10))
    print("\nLargest gap:", gap_durations.max())
else:
    print("No missing hourly intervals.")

print("\n5. FIRST 10 GAPS")

gap_details = pd.DataFrame({
    "previous_timestamp": df.index[:-1],
    "next_timestamp": df.index[1:],
    "gap": time_gaps.values
})

print(
    gap_details[gap_details["gap"] > pd.Timedelta(hours=1)]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 60)
print("TIMESTAMP CHECK COMPLETED")
print("=" * 60)
