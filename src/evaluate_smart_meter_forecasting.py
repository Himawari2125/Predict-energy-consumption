
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path("datasets/processed/smart_meter/forecasting")
MODEL_DIR = Path("models/smart_meter")
RESULT_DIR = Path("results/smart_meter/forecasting")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_interval"
DROP_COLUMNS = ["Timestamp", "target_timestamp", TARGET]

print("=" * 70)
print("SMART METER - FINAL FORECASTING MODEL EVALUATION")
print("=" * 70)

# Load all three chronological splits
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Combine training and validation only
development_data = pd.concat(
    [train, validation],
    ignore_index=True
)

X_train = development_data.drop(columns=DROP_COLUMNS)
y_train = development_data[TARGET]

X_test = test.drop(columns=DROP_COLUMNS)
y_test = test[TARGET]

print("\nDevelopment records:", len(X_train))
print("Final test records:", len(X_test))
print("Input features:", X_train.shape[1])

# Retrain selected model
final_model = ExtraTreesRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

print("\nTraining final Extra Trees model...")
final_model.fit(X_train, y_train)

# Predictions on untouched test set
predictions = final_model.predict(X_test)

# Persistence baseline
baseline_predictions = test["Electricity_Consumed"].values

def calculate_metrics(actual, predicted, name):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

metrics = [
    calculate_metrics(
        y_test,
        baseline_predictions,
        "Persistence Baseline"
    ),
    calculate_metrics(
        y_test,
        predictions,
        "Extra Trees"
    )
]

metrics_df = pd.DataFrame(metrics)

# Calculate MAE improvement over baseline
baseline_mae = metrics_df.loc[
    metrics_df["Model"] == "Persistence Baseline", "MAE"
].iloc[0]

model_mae = metrics_df.loc[
    metrics_df["Model"] == "Extra Trees", "MAE"
].iloc[0]

improvement = (
    (baseline_mae - model_mae) / baseline_mae
) * 100

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(metrics_df.to_string(index=False))
print(f"\nMAE improvement over baseline: {improvement:.2f}%")

# Save test predictions
prediction_df = pd.DataFrame({
    "Timestamp": test["Timestamp"],
    "Actual_Consumption": y_test,
    "Predicted_Consumption": predictions,
    "Baseline_Prediction": baseline_predictions,
    "Prediction_Error": y_test.values - predictions
})

prediction_path = RESULT_DIR / "test_predictions.csv"
prediction_df.to_csv(prediction_path, index=False)

# Save metrics
metrics_path = RESULT_DIR / "final_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

# Save feature importance
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": final_model.feature_importances_
}).sort_values("Importance", ascending=False)

importance_path = RESULT_DIR / "feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

# Save final model
model_path = MODEL_DIR / "final_forecasting_model.pkl"
joblib.dump(final_model, model_path)

print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))

print("\nSaved files:")
print(model_path)
print(prediction_path)
print(metrics_path)
print(importance_path)

print("\n" + "=" * 70)
print("FINAL FORECASTING EVALUATION COMPLETED")
print("=" * 70)
