
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

INPUT = Path(
    "results/london_homes/forecasting/test_predictions.csv"
)

OUTPUT = Path(
    "results/london_homes/forecasting/plots"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("LONDON HOMES - FORECASTING DIAGNOSTIC PLOTS")
print("=" * 70)

df = pd.read_csv(
    INPUT,
    parse_dates=["Date", "Target_Date"]
)

df["Error"] = df["Target"] - df["Predicted_KWH"]
df["Absolute_Error"] = df["Error"].abs()
df["Month"] = df["Target_Date"].dt.to_period("M").astype(str)

# 1. Actual vs predicted scatter plot
print("\n1. Creating actual vs predicted scatter plot...")

sample = df.sample(
    n=min(20000, len(df)),
    random_state=42
)

plt.figure(figsize=(9, 7))
plt.scatter(
    sample["Target"],
    sample["Predicted_KWH"],
    alpha=0.25,
    s=10
)

maximum = max(
    sample["Target"].max(),
    sample["Predicted_KWH"].max()
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--"
)

plt.xlabel("Actual consumption (kWh)")
plt.ylabel("Predicted consumption (kWh)")
plt.title("London Homes: Actual vs Predicted")
plt.tight_layout()

plt.savefig(
    OUTPUT / "actual_vs_predicted.png",
    dpi=150
)
plt.close()

# 2. Prediction error distribution
print("2. Creating prediction error distribution...")

plt.figure(figsize=(9, 6))
plt.hist(
    df["Error"],
    bins=100
)

plt.xlabel("Prediction error (kWh)")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.tight_layout()

plt.savefig(
    OUTPUT / "prediction_error_distribution.png",
    dpi=150
)
plt.close()

# 3. Monthly MAE
print("3. Creating monthly error analysis...")

monthly = df.groupby("Month").agg(
    MAE=("Absolute_Error", "mean"),
    RMSE=("Error", lambda x: np.sqrt((x ** 2).mean())),
    Records=("Error", "count")
).reset_index()

monthly.to_csv(
    OUTPUT / "monthly_error_metrics.csv",
    index=False
)

plt.figure(figsize=(12, 6))
plt.plot(
    monthly["Month"],
    monthly["MAE"],
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("MAE (kWh)")
plt.title("Monthly Forecasting Error")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "monthly_mae.png",
    dpi=150
)
plt.close()

# 4. One household's actual vs predicted timeline
print("4. Creating household prediction timeline...")

household_counts = df["LCLid"].value_counts()
selected_household = household_counts.index[0]

household = df[
    df["LCLid"] == selected_household
].sort_values("Target_Date")

plt.figure(figsize=(13, 6))

plt.plot(
    household["Target_Date"],
    household["Target"],
    label="Actual",
    linewidth=1.5
)

plt.plot(
    household["Target_Date"],
    household["Predicted_KWH"],
    label="Predicted",
    linewidth=1.2
)

plt.xlabel("Date")
plt.ylabel("Consumption (kWh)")
plt.title(
    f"Actual vs Predicted Consumption - {selected_household}"
)

plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    OUTPUT / "household_prediction_timeline.png",
    dpi=150
)
plt.close()

# 5. Household-level MAE distribution
print("5. Creating household-level error distribution...")

household_metrics = df.groupby("LCLid").agg(
    MAE=("Absolute_Error", "mean"),
    Records=("Absolute_Error", "count")
).reset_index()

household_metrics.to_csv(
    OUTPUT / "household_error_metrics.csv",
    index=False
)

plt.figure(figsize=(9, 6))
plt.hist(
    household_metrics["MAE"],
    bins=50
)

plt.xlabel("Household MAE (kWh)")
plt.ylabel("Number of households")
plt.title("Distribution of Household Forecasting Errors")
plt.tight_layout()

plt.savefig(
    OUTPUT / "household_mae_distribution.png",
    dpi=150
)
plt.close()

# 6. Summary
print("\n6. DIAGNOSTIC SUMMARY")

print("Test records:", len(df))
print("Households evaluated:", df["LCLid"].nunique())
print("Overall MAE:", round(df["Absolute_Error"].mean(), 4))
print(
    "Overall RMSE:",
    round(np.sqrt((df["Error"] ** 2).mean()), 4)
)

print("\nHousehold MAE statistics:")
print(household_metrics["MAE"].describe())

print("\nMonthly metrics:")
print(monthly.to_string(index=False))

print("\nSelected household:", selected_household)

print("\nSaved charts:")
for file in OUTPUT.glob("*.png"):
    print(file)

print("\n" + "=" * 70)
print("LONDON FORECASTING PLOTS COMPLETED")
print("=" * 70)
