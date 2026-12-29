
from pathlib import Path

import numpy as np
import pandas as pd

from backend.model_loader import (
    FEATURE_COLUMNS,
    load_models,
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "processed"
    / "household_power_consumption_cleaned.csv"
)

# Load models once when the predictor module is imported.
MODELS = load_models()


def load_historical_data():
    """Load cleaned household electricity consumption data."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        usecols=["Datetime", "Global_active_power"],
        parse_dates=["Datetime"],
    )

    df = df.sort_values("Datetime")
    df = df.drop_duplicates(subset="Datetime")
    df = df.set_index("Datetime")

    return df


def generate_features(history):
    """Generate the 17 features used during model training."""

    if len(history) < 1440:
        raise ValueError(
            "At least 1440 minutes of historical data are required."
        )

    power = history["Global_active_power"]

    if power.isna().any():
        raise ValueError(
            "Historical data contains missing power readings."
        )

    timestamp = history.index[-1]

    features = {
        "lag_1": power.iloc[-1],
        "lag_5": power.iloc[-5],
        "lag_15": power.iloc[-15],
        "lag_60": power.iloc[-60],
        "lag_1440": power.iloc[-1440],

        "rolling_mean_5": power.iloc[-5:].mean(),
        "rolling_mean_15": power.iloc[-15:].mean(),
        "rolling_mean_60": power.iloc[-60:].mean(),

        "hour": timestamp.hour,
        "day_of_week": timestamp.dayofweek,
        "day_of_month": timestamp.day,
        "month": timestamp.month,
        "is_weekend": int(timestamp.dayofweek >= 5),

        "hour_sin": np.sin(
            2 * np.pi * timestamp.hour / 24
        ),
        "hour_cos": np.cos(
            2 * np.pi * timestamp.hour / 24
        ),
        "weekday_sin": np.sin(
            2 * np.pi * timestamp.dayofweek / 7
        ),
        "weekday_cos": np.cos(
            2 * np.pi * timestamp.dayofweek / 7
        ),
    }

    return pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )


def predict_consumption(horizon):
    """Generate a prediction for the requested horizon."""

    if horizon not in MODELS:
        raise ValueError(
            "Invalid horizon. Choose 1min, 1hour or 24hours."
        )

    history = load_historical_data()

    input_features = generate_features(history)

    model = MODELS[horizon]

    prediction = float(
        model.predict(input_features)[0]
    )

    latest_power = float(
        history["Global_active_power"].iloc[-1]
    )

    timestamp = history.index[-1]

    return {
        "horizon": horizon,
        "prediction_kw": round(prediction, 4),
        "latest_consumption_kw": round(latest_power, 4),
        "persistence_prediction_kw": round(latest_power, 4),
        "last_observation": timestamp.isoformat(),
        "model": {
            "1min": "HistGradientBoosting C",
            "1hour": "HistGradientBoosting C",
            "24hours": "HistGradientBoosting A",
        }[horizon],
    }
