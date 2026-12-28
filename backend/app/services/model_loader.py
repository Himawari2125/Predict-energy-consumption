
import joblib
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATHS = {
    "household_power": (
        "models/final_energy_forecasting_model.pkl"
    ),
    "smart_meter_forecasting": (
        "models/smart_meter/final_forecasting_model.pkl"
    ),
    "smart_meter_anomaly": (
        "models/smart_meter/final_anomaly_model.pkl"
    ),
    "london_homes": (
        "models/london_homes/final_forecasting_model.pkl"
    ),
}


def load_models():
    """Load all trained ML models into memory."""

    loaded_models = {}

    for model_name, relative_path in MODEL_PATHS.items():
        model_path = PROJECT_ROOT / relative_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        loaded_models[model_name] = joblib.load(model_path)

        print(f"[EnergyAI] Loaded model: {model_name}")

    return loaded_models


MODEL_REGISTRY = load_models()


def get_model_status():
    """Return information about loaded models."""

    status = {}

    for name, model in MODEL_REGISTRY.items():
        status[name] = {
            "loaded": True,
            "model_type": type(model).__name__,
            "expected_features": getattr(
                model, "n_features_in_", None
            )
        }

    return status
