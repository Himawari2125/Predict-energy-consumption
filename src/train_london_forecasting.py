
import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path("datasets/processed/london_homes/forecasting")
MODEL_DIR = Path("models/london_homes")
RESULT_DIR = Path("results/london_homes/forecasting")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "KWH",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7_readings",
    "rolling_mean_14_readings",
    "rolling_mean_30_readings",
    "target_day_of_week",
    "target_month",
    "target_day",
    "target_is_weekend",
    "target_day_sin",
    "target_day_cos",
    "target_month_sin",
    "target_month_cos"
]

USECOLS = FEATURES + ["Target"]

DTYPES = {
    "KWH": "float32",
    "lag_1": "float32",
    "lag_7": "float32",
    "lag_14": "float32",
    "lag_30": "float32",
    "rolling_mean_7_readings": "float32",
    "rolling_mean_14_readings": "float32",
    "rolling_mean_30_readings": "float32",
    "target_day_of_week": "int8",
    "target_month": "int8",
    "target_day": "int8",
    "target_is_weekend": "int8",
    "target_day_sin": "float32",
    "target_day_cos": "float32",
    "target_month_sin": "float32",
    "target_month_cos": "float32",
    "Target": "float32"
}

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

print("=" * 70)
print("LONDON HOMES - FORECASTING MODEL TRAINING")
print("=" * 70)

# 1. Load datasets
print("\n1. Loading training and validation data...")

start = time.time()

train = pd.read_csv(
    DATA_DIR / "train.csv",
    usecols=USECOLS,
    dtype=DTYPES
)

validation = pd.read_csv(
    DATA_DIR / "validation.csv",
    usecols=USECOLS,
    dtype=DTYPES
)

print("Training records:", len(train))
print("Validation records:", len(validation))

X_train = train[FEATURES]
y_train = train["Target"]

X_val = validation[FEATURES]
y_val = validation["Target"]

del train

# 2. Persistence baseline
print("\n2. Evaluating persistence baseline...")

persistence_predictions = validation["KWH"].to_numpy()

persistence_metrics = calculate_metrics(
    y_val,
    persistence_predictions
)

print("Persistence:", persistence_metrics)

# 3. Seasonal baseline
print("\n3. Evaluating 7-day seasonal baseline...")

seasonal_mask = validation["lag_7"].notna()

seasonal_metrics = calculate_metrics(
    y_val[seasonal_mask],
    validation.loc[seasonal_mask, "lag_7"]
)

print("7-day seasonal baseline:", seasonal_metrics)
print("Seasonal baseline records:", seasonal_mask.sum())

# 4. Train HistGradientBoosting
print("\n4. Training HistGradientBoosting model...")
print("This may take several minutes because the dataset is large.")

model = HistGradientBoostingRegressor(
    max_iter=120,
    learning_rate=0.08,
    max_leaf_nodes=31,
    min_samples_leaf=50,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42
)

model_start = time.time()

model.fit(X_train, y_train)

training_seconds = time.time() - model_start

print("\nModel training completed.")
print("Iterations used:", model.n_iter_)
print("Training time (seconds):", round(training_seconds, 2))

# 5. Validation evaluation
print("\n5. Evaluating ML model...")

predictions = model.predict(X_val)

model_metrics = calculate_metrics(
    y_val,
    predictions
)

print("HistGradientBoosting:", model_metrics)

# 6. Compare models
comparison = pd.DataFrame([
    {
        "Model": "Persistence Baseline",
        **persistence_metrics
    },
    {
        "Model": "7-Day Seasonal Baseline",
        **seasonal_metrics
    },
    {
        "Model": "HistGradientBoosting",
        **model_metrics
    }
])

comparison.to_csv(
    RESULT_DIR / "validation_model_comparison.csv",
    index=False
)

print("\n6. VALIDATION MODEL COMPARISON")
print(comparison.to_string(index=False))

improvement = (
    (persistence_metrics["MAE"] - model_metrics["MAE"])
    / persistence_metrics["MAE"]
) * 100

print("\nMAE improvement over persistence baseline:",
      round(improvement, 2), "%")

# 7. Save model
model_path = MODEL_DIR / "forecasting_model.pkl"

joblib.dump(model, model_path)

print("\n7. SAVED MODEL")
print(model_path)

print("\nTotal execution time (seconds):",
      round(time.time() - start, 2))

print("\n" + "=" * 70)
print("LONDON FORECASTING TRAINING COMPLETED")
print("=" * 70)
