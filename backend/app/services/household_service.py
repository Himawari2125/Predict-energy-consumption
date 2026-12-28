
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.model_loader import MODEL_REGISTRY


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "household_power_hourly.csv"
)

FEATURE_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "active_power_lag_1",
    "active_power_lag_2",
    "active_power_lag_3",
    "active_power_lag_6",
    "active_power_lag_12",
    "active_power_lag_24",
    "active_power_rolling_mean_3",
    "active_power_rolling_mean_6",
    "active_power_rolling_mean_24",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


def predict_household_power():
    """Predict the next hour's household active power."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Household dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["datetime"],
        index_col="datetime"
    )

    df = df.sort_index()

    # Restore the hourly timeline, matching training.
    complete_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h"
    )

    df = df.reindex(complete_index)
    df.index.name = "datetime"

    if len(df) < 25:
        raise ValueError(
            "At least 25 hourly records are required."
        )

    current = df.iloc[-1]
    current_time = df.index[-1]

    if current.isnull().any():
        raise ValueError(
            "The latest hourly reading contains missing values."
        )

    active_power = df["Global_active_power"]

    # Build features using the same logic as training.
    features = {
        "Global_active_power": current["Global_active_power"],
        "Global_reactive_power": current["Global_reactive_power"],
        "Voltage": current["Voltage"],
        "Global_intensity": current["Global_intensity"],
        "Sub_metering_1": current["Sub_metering_1"],
        "Sub_metering_2": current["Sub_metering_2"],
        "Sub_metering_3": current["Sub_metering_3"],
    }

    # Historical lag features.
    for lag in [1, 2, 3, 6, 12, 24]:
        features[f"active_power_lag_{lag}"] = (
            active_power.iloc[-(lag + 1)]
        )

    # Rolling means include the current hour.
    for window in [3, 6, 24]:
        features[f"active_power_rolling_mean_{window}"] = (
            active_power.iloc[-window:].mean()
        )

    # Calendar features for the predicted hour.
    prediction_time = current_time + pd.Timedelta(hours=1)

    hour = prediction_time.hour
    day_of_week = prediction_time.dayofweek
    month = prediction_time.month

    features["hour"] = hour
    features["day_of_week"] = day_of_week
    features["month"] = month
    features["is_weekend"] = int(day_of_week >= 5)

    # Cyclical encoding.
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    features["month_sin"] = np.sin(2 * np.pi * month / 12)
    features["month_cos"] = np.cos(2 * np.pi * month / 12)

    # Preserve the exact training feature order.
    input_data = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    model = MODEL_REGISTRY["household_power"]

    prediction = float(model.predict(input_data)[0])

    return {
        "dataset": "Individual Household Electric Power Consumption",
        "prediction": round(prediction, 4),
        "unit": "kW",
        "current_reading": round(
            float(current["Global_active_power"]), 4
        ),
        "current_timestamp": current_time.isoformat(),
        "predicted_timestamp": prediction_time.isoformat(),
        "forecast_horizon": "1 hour",
        "model": type(model).__name__,
        "feature_count": len(FEATURE_COLUMNS)
    }
