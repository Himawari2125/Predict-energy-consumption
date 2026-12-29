
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "household_power_consumption_cleaned.csv"
)

RESULTS_PATH = PROJECT_ROOT / "results"
RESULTS_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])

# Set datetime index
df = df.set_index("Datetime").sort_index()

# 1. Basic statistics
print("\n1. BASIC STATISTICS")

print(df["Global_active_power"].describe())

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Consumption by hour
df["Hour"] = df.index.hour

hourly_usage = df.groupby("Hour")[
    "Global_active_power"
].mean()

print("\n3. AVERAGE HOURLY CONSUMPTION")
print(hourly_usage)

plt.figure(figsize=(12, 5))
hourly_usage.plot(kind="bar")
plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(RESULTS_PATH / "hourly_consumption.png")
plt.close()

# 4. Daily average consumption
daily_usage = df["Global_active_power"].resample("D").mean()

print("\n4. DAILY CONSUMPTION SUMMARY")
print(daily_usage.describe())

plt.figure(figsize=(14, 5))
daily_usage.plot()
plt.title("Daily Average Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(RESULTS_PATH / "daily_consumption.png")
plt.close()

# 5. Monthly average consumption
monthly_usage = df["Global_active_power"].resample("ME").mean()

print("\n5. MONTHLY AVERAGE CONSUMPTION")
print(monthly_usage)

plt.figure(figsize=(14, 5))
monthly_usage.plot(marker="o")
plt.title("Monthly Average Electricity Consumption")
plt.xlabel("Month")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(RESULTS_PATH / "monthly_consumption.png")
plt.close()

# 6. Correlation analysis
correlation = df[
    [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]
].corr()

print("\n6. CORRELATION MATRIX")
print(correlation.round(3))

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Electricity Measurement Correlation")
plt.tight_layout()
plt.savefig(RESULTS_PATH / "correlation_heatmap.png")
plt.close()

# 7. Distribution
plt.figure(figsize=(10, 5))
sns.histplot(
    df["Global_active_power"],
    bins=60,
    kde=True
)
plt.title("Global Active Power Distribution")
plt.xlabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(RESULTS_PATH / "consumption_distribution.png")
plt.close()

print("\nEDA CHARTS SAVED IN:")
print(RESULTS_PATH)

print("\n" + "=" * 60)
print("EDA COMPLETED")
print("=" * 60)
