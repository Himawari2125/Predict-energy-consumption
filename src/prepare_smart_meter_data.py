
import pandas as pd
from pathlib import Path

DATA_PATH = Path("datasets/smart_meter.csv")
OUTPUT_DIR = Path("datasets/processed/smart_meter")

FORECAST_DIR = OUTPUT_DIR / "forecasting"
ANOMALY_DIR = OUTPUT_DIR / "anomaly"

FORECAST_DIR.mkdir(parents=True, exist_ok=True)
ANOMALY_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("SMART METER - FEATURE ENGINEERING AND DATA SPLITTING")
print("=" * 70)

# --------------------------------------------------
# 1. Load and prepare original dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

numeric_columns = [
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Avg_Past_Consumption"
]

df[numeric_columns] = df[numeric_columns].clip(0, 1)

# --------------------------------------------------
# 2. Forecasting feature engineering
# --------------------------------------------------

forecast_df = df[[
    "Timestamp",
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed"
]].copy()

# Historical lag features
for lag in [1, 2, 4, 8, 48]:
    forecast_df[f"consumption_lag_{lag}"] = (
        forecast_df["Electricity_Consumed"].shift(lag)
    )

# Rolling averages using only previous observations
for window in [4, 8, 48]:
    forecast_df[f"rolling_mean_{window}"] = (
        forecast_df["Electricity_Consumed"]
        .shift(1)
        .rolling(window=window)
        .mean()
    )

# Time features for the interval being predicted
target_timestamp = forecast_df["Timestamp"].shift(-1)

forecast_df["target_hour"] = target_timestamp.dt.hour
forecast_df["target_day_of_week"] = target_timestamp.dt.dayofweek
forecast_df["target_month"] = target_timestamp.dt.month
forecast_df["target_is_weekend"] = (
    target_timestamp.dt.dayofweek >= 5
).astype(float)

forecast_df["target_hour_sin"] = (
    2 * 3.141592653589793
    * forecast_df["target_hour"] / 24
).apply(__import__("math").sin)

forecast_df["target_hour_cos"] = (
    2 * 3.141592653589793
    * forecast_df["target_hour"] / 24
).apply(__import__("math").cos)

# Target: electricity consumption in next 30-minute interval
forecast_df["target_next_interval"] = (
    forecast_df["Electricity_Consumed"].shift(-1)
)

forecast_df["target_timestamp"] = target_timestamp

# Remove rows without sufficient historical data or target
forecast_df.dropna(inplace=True)
forecast_df.reset_index(drop=True, inplace=True)

# --------------------------------------------------
# 3. Anomaly classification feature engineering
# --------------------------------------------------

anomaly_df = df[[
    "Timestamp",
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Anomaly_Label"
]].copy()

anomaly_df["hour"] = anomaly_df["Timestamp"].dt.hour
anomaly_df["day_of_week"] = anomaly_df["Timestamp"].dt.dayofweek
anomaly_df["month"] = anomaly_df["Timestamp"].dt.month
anomaly_df["is_weekend"] = (
    anomaly_df["day_of_week"] >= 5
).astype(int)

anomaly_df["hour_sin"] = (
    2 * 3.141592653589793
    * anomaly_df["hour"] / 24
).apply(__import__("math").sin)

anomaly_df["hour_cos"] = (
    2 * 3.141592653589793
    * anomaly_df["hour"] / 24
).apply(__import__("math").cos)

# --------------------------------------------------
# 4. Chronological split helper
# --------------------------------------------------

def save_chronological_splits(data, directory, target_column):
    total = len(data)

    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    train = data.iloc[:train_end].copy()
    validation = data.iloc[train_end:validation_end].copy()
    test = data.iloc[validation_end:].copy()

    train.to_csv(directory / "train.csv", index=False)
    validation.to_csv(directory / "validation.csv", index=False)
    test.to_csv(directory / "test.csv", index=False)

    print(f"\nTarget: {target_column}")
    print("Total records:", total)
    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Testing:", len(test))

    print("\nDate ranges:")

    for name, split in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        print(
            f"{name}: "
            f"{split['Timestamp'].min()} "
            f"to {split['Timestamp'].max()}"
        )

    print("\nMissing values:")
    print("Train:", train.isnull().sum().sum())
    print("Validation:", validation.isnull().sum().sum())
    print("Test:", test.isnull().sum().sum())

    return train, validation, test

# --------------------------------------------------
# 5. Save forecasting splits
# --------------------------------------------------

print("\n" + "-" * 70)
print("FORECASTING DATASET")
print("-" * 70)

forecast_splits = save_chronological_splits(
    forecast_df,
    FORECAST_DIR,
    "target_next_interval"
)

# --------------------------------------------------
# 6. Save anomaly classification splits
# --------------------------------------------------

print("\n" + "-" * 70)
print("ANOMALY CLASSIFICATION DATASET")
print("-" * 70)

anomaly_splits = save_chronological_splits(
    anomaly_df,
    ANOMALY_DIR,
    "Anomaly_Label"
)

# --------------------------------------------------
# 7. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 70)

print("\nForecasting features:", len(forecast_df.columns))
print("Anomaly classification features:", len(anomaly_df.columns))

print("\nSaved folders:")
print(FORECAST_DIR)
print(ANOMALY_DIR)

print("\n" + "=" * 70)
print("SMART METER DATA PREPARATION COMPLETED")
print("=" * 70)
