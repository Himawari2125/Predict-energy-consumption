
import pandas as pd
import numpy as np

from pathlib import Path

df = pd.read_csv("datasets/smart_meter.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

consumption = df["Electricity_Consumed"]
avg_past = df["Avg_Past_Consumption"]

print("=" * 70)
print("SMART METER - HISTORICAL FEATURE VERIFICATION")
print("=" * 70)

# Compare Avg_Past_Consumption with previous-reading rolling averages
results = []

for window in [2, 4, 8, 12, 24, 48]:
    previous_average = consumption.shift(1).rolling(
        window=window,
        min_periods=window
    ).mean()

    valid = pd.DataFrame({
        "provided": avg_past,
        "calculated": previous_average
    }).dropna()

    results.append({
        "Window_Readings": window,
        "MAE": np.mean(
            np.abs(valid["provided"] - valid["calculated"])
        ),
        "Correlation": valid["provided"].corr(valid["calculated"])
    })

comparison = pd.DataFrame(results)

print("\n1. COMPARISON WITH PREVIOUS-READING ROLLING AVERAGES")
print(comparison.round(4).to_string(index=False))

# Check relationship with current and future consumption
print("\n2. CORRELATION WITH SHIFTED CONSUMPTION")

for shift in [-2, -1, 0, 1, 2]:
    shifted = consumption.shift(shift)
    correlation = avg_past.corr(shifted)

    print(f"Shift {shift:+}: {correlation:.4f}")

print("\nNote:")
print("- Shift -1 means the next reading.")
print("- Shift 0 means the current reading.")
print("- Shift +1 means the previous reading.")

# Check anomaly labels across time
print("\n3. ANOMALY DISTRIBUTION OVER TIME")

df["Month"] = df["Timestamp"].dt.to_period("M").astype(str)

monthly = pd.crosstab(
    df["Month"],
    df["Anomaly_Label"],
    normalize="index"
) * 100

print(monthly.round(2).to_string())

# Check whether data is ready for chronological splitting
print("\n4. CHRONOLOGICAL READINESS")

print("Rows:", len(df))
print("Sorted:", df["Timestamp"].is_monotonic_increasing)
print("Missing values:", df.isnull().sum().sum())

print("\n" + "=" * 70)
print("FEATURE VERIFICATION COMPLETED")
print("=" * 70)
