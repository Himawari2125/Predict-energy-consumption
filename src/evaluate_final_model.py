
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SPLIT_DIR = Path("datasets/processed/splits")
RESULT_DIR = Path("results/final_evaluation")
MODEL_DIR = Path("models")

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("FINAL ENERGY FORECASTING MODEL EVALUATION")
print("=" * 70)

# Load datasets
train_df = pd.read_csv(
    SPLIT_DIR / "train.csv",
    parse_dates=["datetime", "target_datetime"],
    index_col="datetime"
)

validation_df = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    parse_dates=["datetime", "target_datetime"],
    index_col="datetime"
)

test_df = pd.read_csv(
    SPLIT_DIR / "test.csv",
    parse_dates=["datetime", "target_datetime"],
    index_col="datetime"
)

# Combine training and validation data
development_df = pd.concat([train_df, validation_df])

# Load the best hyperparameters selected during tuning
best_config = pd.read_csv(
    "results/tuning/best_configuration.csv"
).iloc[0].to_dict()

# Ensure integer parameters are integers
best_config["max_iter"] = int(best_config["max_iter"])
best_config["max_leaf_nodes"] = int(best_config["max_leaf_nodes"])
best_config["min_samples_leaf"] = int(best_config["min_samples_leaf"])

print("\nTraining records:", len(development_df))
print("Test records:", len(test_df))
print("\nSelected configuration:")
print(best_config)

# Select features
excluded_columns = ["target_next_hour", "target_datetime"]

feature_columns = [
    column for column in development_df.columns
    if column not in excluded_columns
]

X_train = development_df[feature_columns]
y_train = development_df["target_next_hour"]

X_test = test_df[feature_columns]
y_test = test_df["target_next_hour"]

# Train final model
print("\nTraining final model...")

final_model = HistGradientBoostingRegressor(
    **best_config,
    early_stopping=False,
    random_state=42
)

final_model.fit(X_train, y_train)

# Save final model
model_path = MODEL_DIR / "final_energy_forecasting_model.pkl"
joblib.dump(final_model, model_path)

# Predict test data
predictions = final_model.predict(X_test)

# Persistence baseline: next hour = current hour
baseline_predictions = test_df["Global_active_power"].values

# Calculate metrics
def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

model_metrics = calculate_metrics(y_test, predictions)
baseline_metrics = calculate_metrics(y_test, baseline_predictions)

comparison_df = pd.DataFrame([
    {"Model": "Persistence Baseline", **baseline_metrics},
    {"Model": "Tuned HistGradientBoosting", **model_metrics}
])

comparison_df.to_csv(
    RESULT_DIR / "final_model_comparison.csv",
    index=False
)

# Save predictions
predictions_df = pd.DataFrame({
    "target_datetime": test_df["target_datetime"].values,
    "actual_consumption": y_test.values,
    "predicted_consumption": predictions,
    "baseline_prediction": baseline_predictions,
    "absolute_error": np.abs(y_test.values - predictions)
})

predictions_df.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

# Save metrics separately
pd.DataFrame([
    {"Metric": key, "Value": value}
    for key, value in model_metrics.items()
]).to_csv(
    RESULT_DIR / "final_metrics.csv",
    index=False
)

# Improvement over baseline
improvement = (
    (baseline_metrics["MAE"] - model_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(comparison_df.round(4).to_string(index=False))

print(f"\nMAE improvement over baseline: {improvement:.2f}%")

print("\nSaved files:")
print("models/final_energy_forecasting_model.pkl")
print("results/final_evaluation/final_model_comparison.csv")
print("results/final_evaluation/test_predictions.csv")
print("results/final_evaluation/final_metrics.csv")

print("\n" + "=" * 70)
print("FINAL EVALUATION COMPLETED")
print("=" * 70)
