
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "household_power_consumption_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Global_active_power"

HORIZONS = {
    "1min": 1,
    "1hour": 60,
    "24hours": 1440
}

print("=" * 65)
print("FEATURE ENGINEERING - THREE FORECASTING HORIZONS")
print("=" * 65)

# 1. Load cleaned data
df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["Datetime"],
    usecols=["Datetime", TARGET]
)

df = (
    df.dropna(subset=["Datetime"])
    .sort_values("Datetime")
    .drop_duplicates(subset=["Datetime"])
    .set_index("Datetime")
)

print("\nORIGINAL CLEANED RECORDS:", len(df))

# 2. Restore a complete one-minute timeline.
# Missing long-gap timestamps remain NaN.
full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="min"
)

power = df[TARGET].reindex(full_index)
power.index.name = "Datetime"

print("COMPLETE MINUTE TIMELINE:", len(power))
print("MISSING MINUTES ON TIMELINE:", power.isna().sum())

# 3. Create historical lag features
features = pd.DataFrame(index=power.index)

for lag in [1, 5, 15, 60, 1440]:
    features[f"lag_{lag}"] = power.shift(lag)

# 4. Create rolling features
# These use current and previous readings only.
for window in [5, 15, 60]:
    features[f"rolling_mean_{window}"] = (
        power.rolling(
            window=window,
            min_periods=window
        ).mean()
    )

# 5. Calendar features
features["hour"] = power.index.hour
features["day_of_week"] = power.index.dayofweek
features["day_of_month"] = power.index.day
features["month"] = power.index.month
features["is_weekend"] = (
    power.index.dayofweek >= 5
).astype(int)

# 6. Cyclical time features
features["hour_sin"] = np.sin(
    2 * np.pi * features["hour"] / 24
)

features["hour_cos"] = np.cos(
    2 * np.pi * features["hour"] / 24
)

features["weekday_sin"] = np.sin(
    2 * np.pi * features["day_of_week"] / 7
)

features["weekday_cos"] = np.cos(
    2 * np.pi * features["day_of_week"] / 7
)

print("\nTOTAL FEATURES:", len(features.columns))
print("FEATURE NAMES:")
print(features.columns.tolist())

# 7. Create separate forecasting datasets
for name, horizon in HORIZONS.items():

    print("\n" + "-" * 65)
    print(f"CREATING DATASET: {name.upper()}")
    print("FORECAST HORIZON:", horizon, "minutes")

    dataset = features.copy()

    # Exact future timestamp target
    dataset["target"] = power.shift(-horizon)

    # Remove rows with missing historical features or target
    dataset = dataset.dropna()

    # Save dataset
    output_path = (
        OUTPUT_DIR
        / f"household_features_{name}.csv"
    )

    dataset.to_csv(output_path, index_label="Datetime")

    print("FINAL SHAPE:", dataset.shape)
    print("FEATURE COUNT:", len(dataset.columns) - 1)
    print("MISSING VALUES:", dataset.isnull().sum().sum())
    print("SAVED:", output_path)

print("\n" + "=" * 65)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 65)
