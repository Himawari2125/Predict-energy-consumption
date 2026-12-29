
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "1min": 1,
    "1hour": 60,
    "24hours": 1440
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

results = []

print("=" * 75)
print("MACHINE LEARNING MODEL TRAINING")
print("=" * 75)

for horizon_name, horizon_minutes in HORIZONS.items():

    print(f"\n{'=' * 75}")
    print(f"HORIZON: {horizon_name.upper()}")
    print(f"{'=' * 75}")

    file_path = DATA_DIR / f"household_features_{horizon_name}.csv"

    df = pd.read_csv(file_path, parse_dates=["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    start_time = df["Datetime"].min()
    end_time = df["Datetime"].max()
    duration = end_time - start_time

    train_boundary = start_time + duration * TRAIN_RATIO
    validation_boundary = (
        start_time + duration * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    embargo = pd.Timedelta(minutes=horizon_minutes)

    train_mask = df["Datetime"] < train_boundary - embargo

    validation_mask = (
        (df["Datetime"] >= train_boundary)
        & (df["Datetime"] < validation_boundary - embargo)
    )

    train_df = df.loc[train_mask]
    validation_df = df.loc[validation_mask]

    feature_columns = [
        column for column in df.columns
        if column not in ["Datetime", "target"]
    ]

    X_train = train_df[feature_columns]
    y_train = train_df["target"]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df["target"]

    print(f"Training records:   {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")
    print(f"Features:           {len(feature_columns)}")

    models = {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42
        )
    }

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")
        start = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start

        predictions = model.predict(X_validation)

        mae = mean_absolute_error(y_validation, predictions)
        rmse = np.sqrt(mean_squared_error(y_validation, predictions))
        r2 = r2_score(y_validation, predictions)

        actual_values = y_validation.to_numpy()
        predicted_values = np.asarray(predictions)

        smape = np.mean(
            2 * np.abs(actual_values - predicted_values)
            / (
                np.abs(actual_values)
                + np.abs(predicted_values)
                + 1e-8
            )
        ) * 100

        model_filename = (
            f"{model_name.lower()}_{horizon_name}.joblib"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(model, model_path)

        results.append({
            "horizon": horizon_name,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "sMAPE_percent": smape,
            "training_time_seconds": training_time
        })

        print(f"Training time: {training_time:.2f} seconds")
        print(f"MAE:           {mae:.6f}")
        print(f"RMSE:          {rmse:.6f}")
        print(f"R2:            {r2:.6f}")
        print(f"sMAPE:         {smape:.2f}%")
        print(f"Saved model:   {model_path}")

results_df = pd.DataFrame(results)

results_path = RESULTS_DIR / "model_results.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 75)
print("MODEL COMPARISON")
print("=" * 75)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(results_path)

print("\nALL MODEL TRAINING COMPLETED")
