
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.model_loader import MODEL_REGISTRY


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "smart_meter.csv"
)

FEATURE_COLUMNS = [
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_4",
    "consumption_lag_8",
    "consumption_lag_48",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_mean_48",
    "target_hour",
    "target_day_of_week",
    "target_month",
    "target_is_weekend",
    "target_hour_sin",
    "target_hour_cos",
]


def predict_smart_meter():
    """Predict electricity consumption for the next 30-minute interval."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Smart Meter dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    numeric_columns = [
        "Electricity_Consumed",
        "Temperature",
        "Humidity",
        "Wind_Speed",
        "Avg_Past_Consumption",
    ]

    df[numeric_columns] = df[numeric_columns].clip(0, 1)

    # 48 previous observations plus the current observation.
    if len(df) < 49:
        raise ValueError(
            "At least 49 readings are required for forecasting."
        )

    current = df.iloc[-1]
    current_time = current["Timestamp"]

    # Verify the dataset's expected 30-minute interval.
    interval = (
        df["Timestamp"].iloc[-1]
        - df["Timestamp"].iloc[-2]
    )

    if interval != pd.Timedelta(minutes=30):
        raise ValueError(
            "The latest readings are not 30 minutes apart."
        )

    consumption = df["Electricity_Consumed"]

    features = {
        "Electricity_Consumed": current["Electricity_Consumed"],
        "Temperature": current["Temperature"],
        "Humidity": current["Humidity"],
        "Wind_Speed": current["Wind_Speed"],
    }

    # Historical lag features.
    for lag in [1, 2, 4, 8, 48]:
        features[f"consumption_lag_{lag}"] = (
            consumption.iloc[-(lag + 1)]
        )

    # Rolling averages using previous observations only.
    for window in [4, 8, 48]:
        previous_values = consumption.iloc[-(window + 1):-1]

        features[f"rolling_mean_{window}"] = (
            previous_values.mean()
        )

    # Features for the next 30-minute interval.
    prediction_time = current_time + pd.Timedelta(minutes=30)

    target_hour = prediction_time.hour
    target_day = prediction_time.dayofweek
    target_month = prediction_time.month

    features["target_hour"] = target_hour
    features["target_day_of_week"] = target_day
    features["target_month"] = target_month
    features["target_is_weekend"] = float(target_day >= 5)

    features["target_hour_sin"] = np.sin(
        2 * np.pi * target_hour / 24
    )

    features["target_hour_cos"] = np.cos(
        2 * np.pi * target_hour / 24
    )

    # Preserve the exact training feature order.
    input_data = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    model = MODEL_REGISTRY["smart_meter_forecasting"]

    prediction = float(model.predict(input_data)[0])

    return {
        "dataset": "Smart Meter Electricity Consumption",
        "prediction": round(prediction, 6),
        "unit": "normalized dataset scale (0-1)",
        "current_reading": round(
            float(current["Electricity_Consumed"]), 6
        ),
        "current_timestamp": current_time.isoformat(),
        "predicted_timestamp": prediction_time.isoformat(),
        "forecast_horizon": "30 minutes",
        "model": type(model).__name__,
        "feature_count": len(FEATURE_COLUMNS)
    }
