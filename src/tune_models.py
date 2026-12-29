
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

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

CONFIGURATIONS = [
    {"name": "A", "max_iter": 100, "max_leaf_nodes": 15, "learning_rate": 0.08},
    {"name": "B", "max_iter": 150, "max_leaf_nodes": 31, "learning_rate": 0.05},
    {"name": "C", "max_iter": 200, "max_leaf_nodes": 31, "learning_rate": 0.08}
]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

all_results = []

print("=" * 75)
print("HISTGRADIENTBOOSTING HYPERPARAMETER TUNING")
print("=" * 75)

for horizon_name, horizon_minutes in HORIZONS.items():

    print(f"\n{'=' * 75}")
    print(f"HORIZON: {horizon_name.upper()}")
    print(f"{'=' * 75}")

    df = pd.read_csv(
        DATA_DIR / f"household_features_{horizon_name}.csv",
        parse_dates=["Datetime"]
    )

    df = df.sort_values("Datetime").reset_index(drop=True)

    start_time = df["Datetime"].min()
    duration = df["Datetime"].max() - start_time

    train_boundary = start_time + duration * TRAIN_RATIO
    validation_boundary = (
        start_time + duration * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    embargo = pd.Timedelta(minutes=horizon_minutes)

    train_df = df[
        df["Datetime"] < train_boundary - embargo
    ]

    validation_df = df[
        (df["Datetime"] >= train_boundary)
        & (df["Datetime"] < validation_boundary - embargo)
    ]

    feature_columns = [
        c for c in df.columns if c not in ["Datetime", "target"]
    ]

    X_train = train_df[feature_columns]
    y_train = train_df["target"]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df["target"]

    print("Training records:", f"{len(train_df):,}")
    print("Validation records:", f"{len(validation_df):,}")

    for config in CONFIGURATIONS:

        print(f"\nConfiguration {config['name']}: {config}")

        model = HistGradientBoostingRegressor(
            max_iter=config["max_iter"],
            max_leaf_nodes=config["max_leaf_nodes"],
            learning_rate=config["learning_rate"],
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42
        )

        start = time.time()
        model.fit(X_train, y_train)
        training_seconds = time.time() - start

        predictions = model.predict(X_validation)

        mae = mean_absolute_error(y_validation, predictions)
        rmse = np.sqrt(mean_squared_error(y_validation, predictions))
        r2 = r2_score(y_validation, predictions)

        actual = y_validation.to_numpy()
        predicted = np.asarray(predictions)

        smape = np.mean(
            2 * np.abs(actual - predicted)
            / (np.abs(actual) + np.abs(predicted) + 1e-8)
        ) * 100

        all_results.append({
            "horizon": horizon_name,
            "configuration": config["name"],
            "max_iter": config["max_iter"],
            "max_leaf_nodes": config["max_leaf_nodes"],
            "learning_rate": config["learning_rate"],
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "sMAPE_percent": smape,
            "training_time_seconds": training_seconds
        })

        print(f"MAE:  {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"R2:   {r2:.6f}")
        print(f"Time: {training_seconds:.2f} seconds")

        # Save each candidate so the best one can be retained later.
        joblib.dump(
            model,
            MODEL_DIR / f"tuning_{config['name']}_{horizon_name}.joblib"
        )

results_df = pd.DataFrame(all_results)

results_path = RESULTS_DIR / "tuning_results.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 75)
print("TUNING RESULTS")
print("=" * 75)
print(
    results_df.sort_values(["horizon", "MAE"]).to_string(index=False)
)

best_rows = results_df.loc[
    results_df.groupby("horizon")["MAE"].idxmin()
]

best_rows.to_csv(RESULTS_DIR / "best_tuning_results.csv", index=False)

print("\nBEST CONFIGURATIONS BY VALIDATION MAE")
print(best_rows.to_string(index=False))

print("\nResults saved:", results_path)
print("Best configurations saved:", RESULTS_DIR / "best_tuning_results.csv")
print("\nHYPERPARAMETER TUNING COMPLETED")
