
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

DATA_DIR = Path("datasets/processed/smart_meter/forecasting")
MODEL_DIR = Path("models/smart_meter")
RESULT_DIR = Path("results/smart_meter/forecasting")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_interval"

print("=" * 70)
print("SMART METER - ENERGY FORECASTING MODEL TRAINING")
print("=" * 70)

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

# Remove timestamp columns and separate target
DROP_COLUMNS = ["Timestamp", "target_timestamp", TARGET]

X_train = train.drop(columns=DROP_COLUMNS)
y_train = train[TARGET]

X_val = validation.drop(columns=DROP_COLUMNS)
y_val = validation[TARGET]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", X_train.shape[1])

# Evaluation function
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

results = []

# 1. Persistence baseline
baseline_predictions = validation["Electricity_Consumed"].values

results.append(
    evaluate_model(
        "Persistence Baseline",
        y_val,
        baseline_predictions
    )
)

# 2. Candidate models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=20,
        l2_regularization=2.0,
        min_samples_leaf=20,
        random_state=42
    )
}

trained_models = {}

for name, model in models.items():
    print(f"\nTraining: {name}")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    results.append(
        evaluate_model(name, y_val, predictions)
    )

    trained_models[name] = model

# Compare validation results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

results_path = RESULT_DIR / "model_comparison_validation.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 70)
print("VALIDATION MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# Select best ML model (baseline is not saved as an ML model)
ml_results = results_df[
    results_df["Model"] != "Persistence Baseline"
]

best_name = ml_results.iloc[0]["Model"]
best_model = trained_models[best_name]

model_path = MODEL_DIR / "best_forecasting_model.pkl"
joblib.dump(best_model, model_path)

print("\nBest ML model:", best_name)
print("Validation MAE:", round(ml_results.iloc[0]["MAE"], 5))
print("Saved model:", model_path)
print("Saved comparison:", results_path)

print("\n" + "=" * 70)
print("FORECASTING MODEL TRAINING COMPLETED")
print("=" * 70)
