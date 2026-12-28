
import pandas as pd
import numpy as np
import time
import joblib

from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

SPLIT_DIR = Path("datasets/processed/splits")
RESULT_DIR = Path("results/tuning")
MODEL_DIR = Path("models")

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("HIST GRADIENT BOOSTING - HYPERPARAMETER TUNING")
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

# Separate features and target
excluded_columns = [
    "target_next_hour",
    "target_datetime"
]

feature_columns = [
    column for column in train_df.columns
    if column not in excluded_columns
]

X_train = train_df[feature_columns]
y_train = train_df["target_next_hour"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["target_next_hour"]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_validation))
print("Input features:", len(feature_columns))

# Hyperparameter configurations
configurations = [
    {
        "max_iter": 200,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "min_samples_leaf": 20
    },
    {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "min_samples_leaf": 20
    },
    {
        "max_iter": 400,
        "learning_rate": 0.03,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "min_samples_leaf": 20
    },
    {
        "max_iter": 250,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
        "min_samples_leaf": 30
    },
    {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 5.0,
        "min_samples_leaf": 30
    },
    {
        "max_iter": 250,
        "learning_rate": 0.08,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
        "min_samples_leaf": 30
    },
    {
        "max_iter": 300,
        "learning_rate": 0.03,
        "max_leaf_nodes": 45,
        "l2_regularization": 5.0,
        "min_samples_leaf": 30
    },
    {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.0,
        "min_samples_leaf": 20
    }
]

results = []
best_model = None
best_mae = float("inf")
best_config = None

print("\nStarting tuning...")

for number, config in enumerate(configurations, start=1):

    print(f"\nConfiguration {number}/{len(configurations)}")
    print(config)

    model = HistGradientBoostingRegressor(
        **config,
        early_stopping=False,
        random_state=42
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    elapsed_time = time.perf_counter() - start_time

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            predictions
        )
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    results.append({
        "Configuration": number,
        **config,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Time_Seconds": elapsed_time
    })

    print(f"MAE: {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")
    print(f"R2: {r2:.4f}")
    print(f"Time: {elapsed_time:.2f} seconds")

    if mae < best_mae:
        best_mae = mae
        best_model = model
        best_config = config.copy()

# Save tuning results
results_df = pd.DataFrame(results)

results_df.sort_values(
    by="MAE",
    ascending=True,
    inplace=True
)

results_df.to_csv(
    RESULT_DIR / "tuning_results.csv",
    index=False
)

# Save best model
joblib.dump(
    best_model,
    MODEL_DIR / "best_hist_gradient_boosting.pkl"
)

# Save best configuration
pd.DataFrame([best_config]).to_csv(
    RESULT_DIR / "best_configuration.csv",
    index=False
)

print("\n" + "=" * 70)
print("TUNING RESULTS")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

print("\nBEST CONFIGURATION")
print(best_config)

print(f"\nBest validation MAE: {best_mae:.4f} kW")

print("\nSaved model:")
print("models/best_hist_gradient_boosting.pkl")

print("\nSaved results:")
print("results/tuning/tuning_results.csv")
print("results/tuning/best_configuration.csv")

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 70)
