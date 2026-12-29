
from pathlib import Path
import joblib

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Exact feature order used during model training
FEATURE_COLUMNS = [
    "lag_1",
    "lag_5",
    "lag_15",
    "lag_60",
    "lag_1440",
    "rolling_mean_5",
    "rolling_mean_15",
    "rolling_mean_60",
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]

# Final models selected using validation results
MODEL_FILES = {
    "1min": "tuning_C_1min.joblib",
    "1hour": "tuning_C_1hour.joblib",
    "24hours": "tuning_A_24hours.joblib",
}


def load_models():
    """Load all selected forecasting models."""
    models = {}

    for horizon, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[horizon] = joblib.load(model_path)

    return models


def get_model_status():
    """Return model availability information."""
    return {
        horizon: (MODEL_DIR / filename).exists()
        for horizon, filename in MODEL_FILES.items()
    }
