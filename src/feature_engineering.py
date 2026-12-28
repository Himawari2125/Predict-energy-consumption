
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("datasets/processed/household_power_hourly.csv")
OUTPUT_PATH = Path("datasets/processed/household_power_features.csv")

print("=" * 65)
print("ENERGY CONSUMPTION FEATURE ENGINEERING")
print("=" * 65)

# Load hourly dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["datetime"],
    index_col="datetime"
)

print("\n1. Original dataset shape:", df.shape)

# Restore complete hourly timeline
print("\n2. Restoring complete hourly timeline...")

complete_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

df = df.reindex(complete_index)
df.index.name = "datetime"

print("Complete hourly timeline:", len(df))
print("Missing hourly records after reindexing:", df.isnull().any(axis=1).sum())

# Define target
target = "Global_active_power"

# Create next-hour prediction target
print("\n3. Creating next-hour prediction target...")

features = df.copy()

features["target_next_hour"] = df[target].shift(-1)

# Create historical lag features
print("\n4. Creating lag features...")

for lag in [1, 2, 3, 6, 12, 24]:
    features[f"active_power_lag_{lag}"] = df[target].shift(lag)

# Create rolling averages using information available at current hour
print("\n5. Creating rolling average features...")

for window in [3, 6, 24]:
    features[f"active_power_rolling_mean_{window}"] = (
        df[target].rolling(window=window).mean()
    )

# Create time-based features for the hour being predicted
print("\n6. Creating calendar features...")

prediction_time = features.index + pd.Timedelta(hours=1)

features["hour"] = prediction_time.hour
features["day_of_week"] = prediction_time.dayofweek
features["month"] = prediction_time.month
features["is_weekend"] = (
    prediction_time.dayofweek >= 5
).astype(int)

# Cyclical time encoding
features["hour_sin"] = np.sin(
    2 * np.pi * features["hour"] / 24
)

features["hour_cos"] = np.cos(
    2 * np.pi * features["hour"] / 24
)

features["month_sin"] = np.sin(
    2 * np.pi * features["month"] / 12
)

features["month_cos"] = np.cos(
    2 * np.pi * features["month"] / 12
)

# Keep target timestamp for verification
features["target_datetime"] = prediction_time

# Remove rows where required features or target are unavailable
print("\n7. Removing rows with unavailable features...")

features.dropna(inplace=True)

# Save features
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

features.to_csv(OUTPUT_PATH)

# Summary
print("\n8. FEATURE ENGINEERING SUMMARY")

print("Final dataset shape:", features.shape)
print("Number of records:", len(features))
print("Number of columns:", len(features.columns))

print("\n9. FEATURE COLUMN NAMES")

for column in features.columns:
    print("-", column)

print("\n10. TARGET PREVIEW")

print(
    features[
        [target, "target_next_hour", "target_datetime"]
    ].head(10).to_string()
)

print("\n11. MISSING VALUES")
print(features.isnull().sum().sum())

print("\n12. TARGET STATISTICS")
print(features["target_next_hour"].describe().round(3))

print("\nSaved file:", OUTPUT_PATH)

print("\n" + "=" * 65)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 65)
