
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("datasets/processed/household_power_hourly.csv")
OUTPUT_DIR = Path("results/eda")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Load processed dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["datetime"],
    index_col="datetime"
)

print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# Basic statistics
print("\n2. DESCRIPTIVE STATISTICS")
print(df.describe().round(3))

# Check missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# Target variable
target = "Global_active_power"

# 1. Electricity consumption over time
print("\n4. Creating time-series graph...")

plt.figure(figsize=(15, 5))
plt.plot(df.index, df[target], linewidth=0.5)
plt.title("Household Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "consumption_over_time.png", dpi=300)
plt.close()

# 2. Distribution of consumption
print("Creating consumption distribution graph...")

plt.figure(figsize=(10, 5))
plt.hist(df[target], bins=50, edgecolor="black")
plt.title("Distribution of Global Active Power")
plt.xlabel("Global Active Power (kW)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "consumption_distribution.png", dpi=300)
plt.close()

# 3. Average consumption by hour
print("Creating hourly consumption graph...")

hourly_pattern = df.groupby(df.index.hour)[target].mean()

plt.figure(figsize=(10, 5))
hourly_pattern.plot(kind="bar")
plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Active Power (kW)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hourly_consumption.png", dpi=300)
plt.close()

# 4. Average consumption by day of week
print("Creating weekly consumption graph...")

weekday_pattern = df.groupby(df.index.dayofweek)[target].mean()

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_pattern.index = weekday_names

plt.figure(figsize=(10, 5))
weekday_pattern.plot(kind="bar")
plt.title("Average Electricity Consumption by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Active Power (kW)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "weekly_consumption.png", dpi=300)
plt.close()

# 5. Average monthly consumption
print("Creating monthly consumption graph...")

monthly_pattern = df.groupby(df.index.month)[target].mean()

month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

monthly_pattern.index = [
    month_names[int(month) - 1]
    for month in monthly_pattern.index
]

plt.figure(figsize=(10, 5))
monthly_pattern.plot(kind="bar")
plt.title("Average Electricity Consumption by Month")
plt.xlabel("Month")
plt.ylabel("Average Active Power (kW)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_consumption.png", dpi=300)
plt.close()

# Print key observations
print("\n5. KEY CONSUMPTION STATISTICS")

print("Average consumption:", round(df[target].mean(), 3), "kW")
print("Maximum hourly average:", round(df[target].max(), 3), "kW")
print("Minimum hourly average:", round(df[target].min(), 3), "kW")

print("\nHighest consumption hour:")
print(hourly_pattern.idxmax(), ":", round(hourly_pattern.max(), 3), "kW")

print("\nLowest consumption hour:")
print(hourly_pattern.idxmin(), ":", round(hourly_pattern.min(), 3), "kW")

print("\nHighest consumption weekday:")
print(weekday_pattern.idxmax(), ":", round(weekday_pattern.max(), 3), "kW")

print("\nLowest consumption weekday:")
print(weekday_pattern.idxmin(), ":", round(weekday_pattern.min(), 3), "kW")

print("\n6. GRAPH FILES SAVED IN:", OUTPUT_DIR)

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)
