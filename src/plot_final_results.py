
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

DATA_PATH = Path("results/final_evaluation/test_predictions.csv")
PLOT_DIR = Path("results/final_evaluation/plots")

PLOT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FINAL MODEL - PERFORMANCE VISUALIZATION")
print("=" * 65)

df = pd.read_csv(DATA_PATH, parse_dates=["target_datetime"])

df["residual"] = (
    df["actual_consumption"] - df["predicted_consumption"]
)

df["absolute_error"] = df["residual"].abs()
df["hour"] = df["target_datetime"].dt.hour

# --------------------------------------------------
# 1. Actual vs Predicted - First 7 Test Days
# --------------------------------------------------

sample = df.head(168)

plt.figure(figsize=(14, 6))

plt.plot(
    sample["target_datetime"],
    sample["actual_consumption"],
    label="Actual Consumption",
    linewidth=2
)

plt.plot(
    sample["target_datetime"],
    sample["predicted_consumption"],
    label="Predicted Consumption",
    linewidth=2
)

plt.title("Actual vs Predicted Energy Consumption - First 7 Test Days")
plt.xlabel("Date and Time")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "actual_vs_predicted_timeseries.png",
    dpi=150
)
plt.close()

# --------------------------------------------------
# 2. Actual vs Predicted - Scatter Plot
# --------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    df["actual_consumption"],
    df["predicted_consumption"],
    alpha=0.35
)

minimum = min(
    df["actual_consumption"].min(),
    df["predicted_consumption"].min()
)

maximum = max(
    df["actual_consumption"].max(),
    df["predicted_consumption"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted Consumption")
plt.xlabel("Actual Consumption (kW)")
plt.ylabel("Predicted Consumption (kW)")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "actual_vs_predicted_scatter.png",
    dpi=150
)
plt.close()

# --------------------------------------------------
# 3. Prediction Error Distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    df["residual"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero Error"
)

plt.title("Prediction Error Distribution")
plt.xlabel("Prediction Error (Actual - Predicted) in kW")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "prediction_error_distribution.png",
    dpi=150
)
plt.close()

# --------------------------------------------------
# 4. Average Absolute Error by Hour
# --------------------------------------------------

hourly_error = (
    df.groupby("hour")["absolute_error"]
    .mean()
    .reindex(range(24))
)

plt.figure(figsize=(12, 6))

plt.bar(
    hourly_error.index,
    hourly_error.values
)

plt.title("Average Prediction Error by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Mean Absolute Error (kW)")
plt.xticks(range(24))
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "error_by_hour.png",
    dpi=150
)
plt.close()

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nGenerated graphs:")

for file in sorted(PLOT_DIR.glob("*.png")):
    print(f"- {file}")

print("\nOverall test MAE:", round(df["absolute_error"].mean(), 4), "kW")
print("Overall test RMSE:", round(
    np.sqrt((df["residual"] ** 2).mean()), 4
), "kW")

print("\n" + "=" * 65)
print("VISUALIZATION COMPLETED")
print("=" * 65)
