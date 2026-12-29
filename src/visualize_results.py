
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "1min": {
        "minutes": 1,
        "model": "tuning_C_1min.joblib",
        "baseline": "lag_1",
        "plot_minutes": 1440
    },
    "1hour": {
        "minutes": 60,
        "model": "tuning_C_1hour.joblib",
        "baseline": "lag_1",
        "plot_minutes": 10080
    },
    "24hours": {
        "minutes": 1440,
        "model": "tuning_A_24hours.joblib",
        "baseline": "lag_1",
        "plot_minutes": 43200
    }
}

test_results = pd.read_csv(RESULTS_DIR / "test_results.csv")

# 1. Test MAE comparison
for horizon in HORIZONS:
    subset = test_results[test_results["horizon"] == horizon]

    plt.figure(figsize=(9, 5))
    plt.bar(subset["model"], subset["MAE"])
    plt.title(f"Test MAE Comparison - {horizon}")
    plt.ylabel("Mean Absolute Error (kW)")
    plt.xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    output = RESULTS_DIR / f"test_mae_{horizon}.png"
    plt.savefig(output, dpi=300)
    plt.close()

    print("Saved:", output)

# 2. Actual vs predicted and residual plots
for horizon, settings in HORIZONS.items():

    print(f"\nCreating plots for {horizon}...")

    df = pd.read_csv(
        DATA_DIR / f"household_features_{horizon}.csv",
        parse_dates=["Datetime"]
    )

    df = df.sort_values("Datetime").reset_index(drop=True)

    start_time = df["Datetime"].min()
    duration = df["Datetime"].max() - start_time

    validation_boundary = (
        start_time + duration * 0.85
    )

    test_df = df[
        df["Datetime"] >= validation_boundary
    ].copy()

    feature_columns = [
        c for c in df.columns
        if c not in ["Datetime", "target"]
    ]

    model = joblib.load(MODEL_DIR / settings["model"])

    predictions = model.predict(test_df[feature_columns])

    test_df["Predicted"] = predictions
    test_df["Residual"] = (
        test_df["target"] - test_df["Predicted"]
    )

    # Select an initial period for readable plots.
    plot_end = (
        test_df["Datetime"].min()
        + pd.Timedelta(minutes=settings["plot_minutes"])
    )

    plot_df = test_df[
        test_df["Datetime"] < plot_end
    ].copy()

    # Actual vs predicted
    plt.figure(figsize=(14, 5))
    plt.plot(
        plot_df["Datetime"],
        plot_df["target"],
        label="Actual",
        linewidth=1
    )
    plt.plot(
        plot_df["Datetime"],
        plot_df["Predicted"],
        label="Predicted",
        linewidth=1
    )
    plt.title(f"Actual vs Predicted Consumption - {horizon}")
    plt.xlabel("Date")
    plt.ylabel("Global Active Power (kW)")
    plt.legend()
    plt.tight_layout()

    output = RESULTS_DIR / f"actual_vs_predicted_{horizon}.png"
    plt.savefig(output, dpi=300)
    plt.close()

    print("Saved:", output)

    # Residual distribution
    plt.figure(figsize=(9, 5))
    plt.hist(
        test_df["Residual"],
        bins=60,
        edgecolor="black"
    )
    plt.title(f"Prediction Error Distribution - {horizon}")
    plt.xlabel("Residual (Actual - Predicted), kW")
    plt.ylabel("Frequency")
    plt.tight_layout()

    output = RESULTS_DIR / f"residual_distribution_{horizon}.png"
    plt.savefig(output, dpi=300)
    plt.close()

    print("Saved:", output)

print("\nALL EVALUATION VISUALIZATIONS COMPLETED")
