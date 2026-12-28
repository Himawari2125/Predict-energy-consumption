
import pandas as pd
import numpy as np
import time

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Paths
SPLIT_DIR = Path("datasets/processed/splits")
RESULT_DIR = Path("results/model_comparison")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 70)

# Load datasets
print("\n1. Loading training and validation datasets...")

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
target_column = "target_next_hour"

excluded_columns = [
    "target_next_hour",
    "target_datetime"
]

feature_columns = [
    column for column in train_df.columns
    if column not in excluded_columns
]

X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_validation = validation_df[feature_columns]
y_validation = validation_df[target_column]

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Number of input features:", len(feature_columns))

# Define models
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42
    )
}

# Train and evaluate
results = []
prediction_results = {}

print("\n2. TRAINING AND EVALUATING MODELS...")

for name, model in models.items():

    print(f"\nTraining {name}...")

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
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Training_Time_Seconds": elapsed_time
    })

    prediction_results[name] = predictions

    print(f"MAE: {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")
    print(f"R2: {r2:.4f}")
    print(f"Time: {elapsed_time:.2f} seconds")

# Create comparison table
results_df = pd.DataFrame(results)

results_df.sort_values(
    by="MAE",
    ascending=True,
    inplace=True
)

# Save comparison results
results_df.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

# Save validation predictions
predictions_df = pd.DataFrame(
    prediction_results,
    index=validation_df.index
)

predictions_df.insert(
    0,
    "actual",
    y_validation
)

predictions_df.to_csv(
    RESULT_DIR / "validation_predictions.csv"
)

# Display final comparison
print("\n3. FINAL MODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# Identify best model by MAE
best_model = results_df.iloc[0]

print("\n4. BEST MODEL BASED ON VALIDATION MAE")
print("Model:", best_model["Model"])
print(f"MAE: {best_model['MAE']:.4f} kW")
print(f"RMSE: {best_model['RMSE']:.4f} kW")
print(f"R2: {best_model['R2']:.4f}")

print("\n5. SAVED FILES")
print("results/model_comparison/model_comparison.csv")
print("results/model_comparison/validation_predictions.csv")

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETED")
print("=" * 70)
