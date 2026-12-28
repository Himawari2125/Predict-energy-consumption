
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

DATA_PATH = Path("datasets/smart_meter.csv")
RESULT_DIR = Path("results/smart_meter/eda")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SMART METER - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Correct tiny floating-point rounding excess
numeric_columns = [
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Avg_Past_Consumption"
]

df[numeric_columns] = df[numeric_columns].clip(0, 1)

# Extract time features for analysis
df["Hour"] = df["Timestamp"].dt.hour
df["Day"] = df["Timestamp"].dt.day
df["Day_of_Week"] = df["Timestamp"].dt.day_name()
df["Date"] = df["Timestamp"].dt.date

# --------------------------------------------------
# 1. Electricity consumption over time
# --------------------------------------------------

plt.figure(figsize=(14, 5))

plt.plot(
    df["Timestamp"],
    df["Electricity_Consumed"],
    linewidth=0.7
)

plt.title("Smart Meter Electricity Consumption Over Time")
plt.xlabel("Timestamp")
plt.ylabel("Normalized Electricity Consumption")
plt.tight_layout()

plt.savefig(RESULT_DIR / "consumption_over_time.png", dpi=150)
plt.close()

# --------------------------------------------------
# 2. Normal vs abnormal consumption
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Anomaly_Label",
    y="Electricity_Consumed"
)

plt.title("Consumption Distribution by Anomaly Label")
plt.xlabel("Anomaly Label")
plt.ylabel("Normalized Electricity Consumption")
plt.tight_layout()

plt.savefig(RESULT_DIR / "anomaly_consumption_boxplot.png", dpi=150)
plt.close()

# --------------------------------------------------
# 3. Average consumption by hour
# --------------------------------------------------

hourly_consumption = df.groupby("Hour")[
    "Electricity_Consumed"
].mean()

plt.figure(figsize=(12, 5))

plt.plot(
    hourly_consumption.index,
    hourly_consumption.values,
    marker="o"
)

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Normalized Consumption")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(RESULT_DIR / "hourly_consumption.png", dpi=150)
plt.close()

# --------------------------------------------------
# 4. Numerical correlation heatmap
# --------------------------------------------------

plt.figure(figsize=(9, 7))

sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Smart Meter Feature Correlation")
plt.tight_layout()

plt.savefig(RESULT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

# --------------------------------------------------
# 5. Anomaly distribution
# --------------------------------------------------

plt.figure(figsize=(7, 5))

df["Anomaly_Label"].value_counts().plot(
    kind="bar",
    rot=0
)

plt.title("Normal vs Abnormal Record Count")
plt.xlabel("Anomaly Label")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(RESULT_DIR / "anomaly_distribution.png", dpi=150)
plt.close()

# --------------------------------------------------
# 6. Statistical comparison
# --------------------------------------------------

print("\n1. CONSUMPTION STATISTICS BY ANOMALY LABEL")

print(
    df.groupby("Anomaly_Label")[
        "Electricity_Consumed"
    ].agg(["count", "mean", "median", "std", "min", "max"]).round(4)
)

print("\n2. AVERAGE CONSUMPTION BY HOUR")

print(hourly_consumption.round(4).to_string())

print("\n3. AVERAGE CONSUMPTION BY ANOMALY LABEL")

print(
    df.groupby("Anomaly_Label")[numeric_columns]
    .mean()
    .round(4)
)

print("\n4. GENERATED PLOTS")

for file in sorted(RESULT_DIR.glob("*.png")):
    print(file)

print("\n" + "=" * 65)
print("SMART METER EDA COMPLETED")
print("=" * 65)
