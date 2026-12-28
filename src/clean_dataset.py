
import pandas as pd
from pathlib import Path

# File paths
DATA_PATH = Path("datasets/household_power_consumption.txt")
OUTPUT_PATH = Path("datasets/processed/household_power_hourly.csv")

print("=" * 65)
print("HOUSEHOLD ENERGY DATA CLEANING")
print("=" * 65)

# Load dataset
print("\n1. Loading original dataset...")

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    na_values=["?"]
)

print("Original shape:", df.shape)

# Convert Date and Time into one timestamp
print("\n2. Creating timestamp...")

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

df.drop(columns=["Date", "Time"], inplace=True)

# Set datetime as index
df.set_index("datetime", inplace=True)

# Convert measurements to numeric
numeric_columns = df.columns.tolist()

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("Timestamp created successfully.")

# Interpolate only short gaps
print("\n3. Interpolating short gaps...")

df = df.interpolate(
    method="time",
    limit=5,
    limit_area="inside"
)

print("Short gaps interpolated.")

# Convert minute-level readings to hourly averages
print("\n4. Aggregating minute readings into hourly averages...")

hourly_df = df.resample("h").mean()

# Count valid active power readings in each hour
valid_readings = (
    df["Global_active_power"]
    .resample("h")
    .count()
)

# Keep hours with at least 45 valid readings
hourly_df = hourly_df[valid_readings >= 45]

# Remove hours where target is still missing
hourly_df.dropna(
    subset=["Global_active_power"],
    inplace=True
)

# Save processed dataset
print("\n5. Saving processed dataset...")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

hourly_df.to_csv(OUTPUT_PATH)

print("\n6. CLEANING SUMMARY")
print("Original minute records:", len(df))
print("Processed hourly records:", len(hourly_df))
print("Removed/ineligible hours:", len(valid_readings) - len(hourly_df))

print("\n7. REMAINING MISSING VALUES")
print(hourly_df.isnull().sum())

print("\n8. PROCESSED DATASET PREVIEW")
print(hourly_df.head().to_string())

print("\n9. PROCESSED DATASET INFORMATION")
print("Shape:", hourly_df.shape)
print("Start:", hourly_df.index.min())
print("End:", hourly_df.index.max())

print("\nSaved file:", OUTPUT_PATH)

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED")
print("=" * 65)
