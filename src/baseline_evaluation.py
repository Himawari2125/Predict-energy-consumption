
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "1min": {
        "minutes": 1,
        "seasonal_lag": None
    },
    "1hour": {
        "minutes": 60,
        "seasonal_lag": 60
    },
    "24hours": {
        "minutes": 1440,
        "seasonal_lag": 1440
    }
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

results = []

print("=" * 70)
print("BASELINE MODEL EVALUATION - VALIDATION SET")
print("=" * 70)

for name, settings in HORIZONS.items():

    horizon = settings["minutes"]
    seasonal_lag = settings["seasonal_lag"]

    print(f"\nPROCESSING: {name.upper()}")

    file_path = DATA_DIR / f"household_features_{name}.csv"

    df = pd.read_csv(file_path, parse_dates=["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    start_time = df["Datetime"].min()
    end_time = df["Datetime"].max()

    duration = end_time - start_time

    train_boundary = start_time + duration * TRAIN_RATIO

    validation_boundary = (
        start_time
        + duration * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    embargo = pd.Timedelta(minutes=horizon)

    validation_mask = (
        (df["Datetime"] >= train_boundary)
        & (df["Datetime"] < validation_boundary - embargo)
    )

    validation_df = df.loc[validation_mask].copy()

    actual = validation_df["target"]

    # Baseline 1: Most recently available reading
    predictions = {
        "Persistence (lag_1)": validation_df["lag_1"]
    }

    # Baseline 2: Same time in the previous hour/day
    if seasonal_lag is not None:
        predictions[f"Seasonal Naive (lag_{seasonal_lag})"] = (
            validation_df[f"lag_{seasonal_lag}"]
        )

    print("Validation records:", f"{len(validation_df):,}")

    for model_name, predicted in predictions.items():

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(mean_squared_error(actual, predicted))

        r2 = r2_score(actual, predicted)

        smape = (
            np.mean(
                2 * np.abs(actual.to_numpy() - predicted.to_numpy())
                / (
                    np.abs(actual.to_numpy())
                    + np.abs(predicted.to_numpy())
                    + 1e-8
                )
            ) * 100
        )

        results.append({
            "horizon": name,
            "baseline": model_name,
            "validation_records": len(validation_df),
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

results_df = pd.DataFrame(results)

output_path = RESULTS_DIR / "baseline_results.csv"
results_df.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("BASELINE COMPARISON SUMMARY")
print("=" * 70)

print(
    results_df[
        ["horizon", "baseline", "MAE", "RMSE", "R2", "sMAPE_percent"]
    ].to_string(index=False)
)

print("\nResults saved to:")
print(output_path)

print("\nBASELINE EVALUATION COMPLETED")
