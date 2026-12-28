
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.model_loader import MODEL_REGISTRY


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "datasets" / "smart_meter.csv"

THRESHOLD_PATH = (
    PROJECT_ROOT
    / "models"
    / "smart_meter"
    / "anomaly_threshold.json"
)

FEATURE_COLUMNS = [
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
]


def detect_smart_meter_anomaly():
    """Classify the latest Smart Meter reading."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Smart Meter dataset not found: {DATA_PATH}"
        )

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold configuration not found: {THRESHOLD_PATH}"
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

    current = df.iloc[-1]
    timestamp = current["Timestamp"]

    if current[FEATURE_COLUMNS[:4]].isnull().any():
        raise ValueError(
            "Latest Smart Meter reading contains missing values."
        )

    # Generate timestamp features exactly as in training.
    hour = timestamp.hour
    day_of_week = timestamp.dayofweek
    month = timestamp.month

    features = {
        "Electricity_Consumed": current["Electricity_Consumed"],
        "Temperature": current["Temperature"],
        "Humidity": current["Humidity"],
        "Wind_Speed": current["Wind_Speed"],
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": int(day_of_week >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
    }

    input_data = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    model = MODEL_REGISTRY["smart_meter_anomaly"]

    # Find the abnormal class dynamically.
    abnormal_index = list(model.classes_).index("Abnormal")

    probabilities = model.predict_proba(input_data)[0]
    abnormal_probability = float(
        probabilities[abnormal_index]
    )

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    if threshold_config["positive_class"] != "Abnormal":
        raise ValueError(
            "Threshold configuration does not target Abnormal."
        )

    prediction = (
        "Abnormal"
        if abnormal_probability >= threshold
        else "Normal"
    )

    return {
        "dataset": "Smart Meter Electricity Consumption",
        "timestamp": timestamp.isoformat(),
        "prediction": prediction,
        "is_anomaly": prediction == "Abnormal",
        "abnormal_probability": round(
            abnormal_probability, 6
        ),
        "decision_threshold": threshold,
        "model": type(model).__name__,
        "feature_count": len(FEATURE_COLUMNS),
        "threshold_selection_metric": (
            threshold_config["selection_metric"]
        )
    }
