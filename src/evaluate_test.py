
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "1min": 1,
    "1hour": 60,
    "24hours": 1440
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

best_configs = pd.read_csv(
    RESULTS_DIR / "best_tuning_results.csv"
)

all_results = []

print("=" * 75)
print("FINAL MODEL EVALUATION - UNTOUCHED TEST DATA")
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

    # Test set: final chronological period
    test_df = df[
        df["Datetime"] >= validation_boundary
    ].copy()

    feature_columns = [
        column for column in df.columns
        if column not in ["Datetime", "target"]
    ]

    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    print("Test records:", f"{len(test_df):,}")
    print("Test start:", test_df["Datetime"].min())
    print("Test end:", test_df["Datetime"].max())

    predictions_to_evaluate = {
        "Persistence (lag_1)": test_df["lag_1"].to_numpy()
    }

    if horizon_name == "1hour":
        predictions_to_evaluate["Seasonal Naive (lag_60)"] = (
            test_df["lag_60"].to_numpy()
        )

    elif horizon_name == "24hours":
        predictions_to_evaluate["Seasonal Naive (lag_1440)"] = (
            test_df["lag_1440"].to_numpy()
        )

    # Ridge model
    ridge_path = MODEL_DIR / f"ridge_{horizon_name}.joblib"
    ridge_model = joblib.load(ridge_path)

    predictions_to_evaluate["Ridge"] = ridge_model.predict(X_test)

    # Best tuned HistGradientBoosting model
    config_row = best_configs[
        best_configs["horizon"] == horizon_name
    ].iloc[0]

    config_name = config_row["configuration"]

    tuned_path = (
        MODEL_DIR / f"tuning_{config_name}_{horizon_name}.joblib"
    )

    tuned_model = joblib.load(tuned_path)

    predictions_to_evaluate[
        f"HistGradientBoosting_{config_name}"
    ] = tuned_model.predict(X_test)

    for model_name, predictions in predictions_to_evaluate.items():

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        r2 = r2_score(y_test, predictions)

        actual = y_test.to_numpy()

        smape = np.mean(
            2 * np.abs(actual - predictions)
            / (
                np.abs(actual)
                + np.abs(predictions)
                + 1e-8
            )
        ) * 100

        all_results.append({
            "horizon": horizon_name,
            "model": model_name,
            "test_records": len(test_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "sMAPE_percent": smape
        })

        print(f"\n{model_name}")
        print(f"  MAE:   {mae:.6f}")
        print(f"  RMSE:  {rmse:.6f}")
        print(f"  R2:    {r2:.6f}")
        print(f"  sMAPE: {smape:.2f}%")

results_df = pd.DataFrame(all_results)

output_path = RESULTS_DIR / "test_results.csv"
results_df.to_csv(output_path, index=False)

print("\n" + "=" * 75)
print("FINAL TEST COMPARISON")
print("=" * 75)

print(
    results_df.sort_values(
        ["horizon", "MAE"]
    ).to_string(index=False)
)

print("\nTest results saved to:")
print(output_path)

print("\nFINAL TEST EVALUATION COMPLETED")
