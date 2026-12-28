
import pandas as pd
import numpy as np

from pathlib import Path

FILE_PATH = Path("datasets/smart_meter.csv")

print("=" * 70)
print("SMART METER DATASET - QUALITY ANALYSIS")
print("=" * 70)

df = pd.read_csv(FILE_PATH)

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

# 1. Timestamp range
print("\n1. TIMESTAMP INFORMATION")

print("Start:", df["Timestamp"].min())
print("End:", df["Timestamp"].max())

print("Invalid timestamps:", df["Timestamp"].isna().sum())
print("Duplicate timestamps:", df["Timestamp"].duplicated().sum())
print("Chronologically sorted:", df["Timestamp"].is_monotonic_increasing)

# 2. Time interval analysis
print("\n2. TIME INTERVAL ANALYSIS")

time_differences = df["Timestamp"].sort_values().diff().dropna()

print("\nMost common time intervals:")
print(time_differences.value_counts().head(10))

print("\nIntervals other than 30 minutes:")
print((time_differences != pd.Timedelta(minutes=30)).sum())

# 3. Anomaly distribution
print("\n3. ANOMALY LABEL DISTRIBUTION")

print(df["Anomaly_Label"].value_counts(dropna=False))

print("\nAnomaly percentages:")
print(
    (df["Anomaly_Label"].value_counts(normalize=True) * 100).round(2)
)

# 4. Numerical range analysis
print("\n4. NUMERICAL RANGE CHECK")

numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    print(f"\n{column}")
    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())
    print("Mean:", round(df[column].mean(), 4))
    print("Values outside 0-1:", ((df[column] < 0) | (df[column] > 1)).sum())

# 5. Missing values
print("\n5. MISSING VALUE CHECK")

print(df.isnull().sum())

# 6. Correlation
print("\n6. NUMERICAL CORRELATION")

print(df[numeric_columns].corr().round(3))

# 7. Timestamp gaps
print("\n7. TIMESTAMP GAP SUMMARY")

sorted_timestamps = df["Timestamp"].dropna().sort_values()
differences = sorted_timestamps.diff().dropna()

print("Normal 30-minute intervals:",
      (differences == pd.Timedelta(minutes=30)).sum())

print("Intervals greater than 30 minutes:",
      (differences > pd.Timedelta(minutes=30)).sum())

print("Intervals less than 30 minutes:",
      (differences < pd.Timedelta(minutes=30)).sum())

print("\n" + "=" * 70)
print("QUALITY ANALYSIS COMPLETED")
print("=" * 70)
