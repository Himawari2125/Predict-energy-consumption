
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

SPLIT_DIR = Path("datasets/processed/splits")
RESULT_DIR = Path("results")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("BASELINE ENERGY FORECASTING MODEL")
print("=" * 65)

# Load validation dataset only
validation = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    parse_dates=["datetime", "target_datetime"],
    index_col="datetime"
)

# Actual next-hour consumption
y_actual = validation["target_next_hour"]

# Persistence prediction:
# Next-hour consumption = current-hour consumption
y_predicted = validation["Global_active_power"]

# Calculate evaluation metrics
mae = mean_absolute_error(y_actual, y_predicted)

rmse = np.sqrt(
    mean_squared_error(y_actual, y_predicted)
)

r2 = r2_score(y_actual, y_predicted)

# Display results
print("\n1. MODEL INFORMATION")
print("Model: Persistence Forecasting")
print("Prediction: Next hour")
print("Evaluation dataset: Validation")

print("\n2. EVALUATION METRICS")
print(f"MAE:  {mae:.4f} kW")
print(f"RMSE: {rmse:.4f} kW")
print(f"R2:   {r2:.4f}")

# Save predictions
predictions = pd.DataFrame({
    "actual": y_actual,
    "predicted": y_predicted
})

predictions.to_csv(
    RESULT_DIR / "baseline_predictions.csv"
)

# Save metrics
metrics = pd.DataFrame([{
    "model": "Persistence Baseline",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

metrics.to_csv(
    RESULT_DIR / "baseline_metrics.csv",
    index=False
)

print("\n3. SAMPLE PREDICTIONS")
print(predictions.head(10).round(3).to_string())

print("\n4. SAVED FILES")
print("results/baseline_predictions.csv")
print("results/baseline_metrics.csv")

print("\n" + "=" * 65)
print("BASELINE MODEL COMPLETED")
print("=" * 65)
