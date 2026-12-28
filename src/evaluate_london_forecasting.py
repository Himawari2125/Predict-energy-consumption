
import pandas as pd
import numpy as np
import joblib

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

def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

print("=" * 70)
print("LONDON HOMES - FINAL FORECASTING EVALUATION")
print("=" * 70)

# 1. Load datasets
print("\n1. Loading datasets...")

train = pd.read_csv(
    DATA_DIR / "train.csv",
    usecols=FEATURES + ["Target"],
    dtype=DTYPES
)

validation = pd.read_csv(
    DATA_DIR / "validation.csv",
    usecols=FEATURES + ["Target"],
    dtype=DTYPES
)

test = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype=DTYPES,
    parse_dates=["Date", "Target_Date"]
)

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Test records:", len(test))

# 2. Combine training and validation
print("\n2. Combining training and validation data...")

combined = pd.concat(
    [train, validation],
    ignore_index=True
)

X_train = combined[FEATURES]
y_train = combined["Target"]

X_test = test[FEATURES]
y_test = test["Target"]

print("Final training records:", len(combined))

del train, validation, combined

# 3. Train final model
print("\n3. Training final HistGradientBoosting model...")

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

model.fit(X_train, y_train)

print("Final model training completed.")
print("Iterations used:", model.n_iter_)

# 4. Test predictions
print("\n4. Predicting unseen test records...")

predictions = model.predict(X_test)

# 5. Baseline evaluation
print("\n5. Evaluating baselines...")

persistence = metrics(
    y_test,
    test["KWH"]
)

seasonal_mask = test["lag_7"].notna()

seasonal = metrics(
    y_test[seasonal_mask],
    test.loc[seasonal_mask, "lag_7"]
)

model_results = metrics(
    y_test,
    predictions
)

# 6. Compare models
comparison = pd.DataFrame([
    {
        "Model": "Persistence Baseline",
        **persistence
    },
    {
        "Model": "7-Day Seasonal Baseline",
        **seasonal
    },
    {
        "Model": "HistGradientBoosting",
        **model_results
    }
])

comparison.to_csv(
    RESULT_DIR / "final_model_comparison.csv",
    index=False
)

print("\n6. FINAL TEST RESULTS")
print(comparison.to_string(index=False))

improvement = (
    (persistence["MAE"] - model_results["MAE"])
    / persistence["MAE"]
) * 100

print("\nMAE improvement over persistence:",
      round(improvement, 2), "%")

# 7. Save predictions
print("\n7. Saving test predictions...")

output = test[
    ["LCLid", "Date", "Target_Date", "Target"]
].copy()

output["Predicted_KWH"] = predictions
output["Absolute_Error"] = np.abs(
    output["Target"] - output["Predicted_KWH"]
)

output.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

# 8. Save metrics
comparison.to_csv(
    RESULT_DIR / "final_metrics.csv",
    index=False
)

# 9. Save final model
model_path = MODEL_DIR / "final_forecasting_model.pkl"

joblib.dump(model, model_path)

print("\n8. SAVED FILES")
print("Model:", model_path)
print("Predictions:", RESULT_DIR / "test_predictions.csv")
print("Metrics:", RESULT_DIR / "final_metrics.csv")

print("\n" + "=" * 70)
print("FINAL LONDON FORECASTING EVALUATION COMPLETED")
print("=" * 70)
