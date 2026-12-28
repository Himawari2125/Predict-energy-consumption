
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.services.model_loader import get_model_status

from app.services.household_service import (
    predict_household_power
)

from app.services.smart_meter_service import (
    predict_smart_meter
)

from app.services.smart_meter_anomaly_service import (
    detect_smart_meter_anomaly
)


# Initialize application
app = FastAPI(
    title="EnergyAI API",
    description=(
        "AI-powered energy consumption forecasting "
        "and anomaly detection system."
    ),
    version="1.0.0"
)


# React frontend CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Root endpoint
@app.get("/")
def root():
    return {
        "message": "Welcome to EnergyAI API",
        "status": "running",
        "version": "1.0.0"
    }


# Backend health check
@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "application": "EnergyAI",
        "backend": "FastAPI"
    }


# Available datasets
@app.get("/api/datasets")
def get_datasets():
    return {
        "datasets": [
            {
                "id": "household_power",
                "name": "Individual Household Electric Power Consumption",
                "capabilities": ["forecasting"],
                "model": "HistGradientBoostingRegressor"
            },
            {
                "id": "smart_meter",
                "name": "Smart Meter Electricity Consumption",
                "capabilities": [
                    "forecasting",
                    "anomaly_detection"
                ],
                "models": [
                    "ExtraTreesRegressor",
                    "RandomForestClassifier"
                ]
            },
            {
                "id": "london_homes",
                "name": "London Homes Energy Data",
                "capabilities": ["forecasting"],
                "model": "HistGradientBoostingRegressor"
            }
        ]
    }


# Trained ML model status
@app.get("/api/models/status")
def models_status():
    return {
        "status": "success",
        "models": get_model_status()
    }


# Household Power prediction
@app.get("/api/predict/household-power")
def household_power_prediction():
    try:
        return {
            "status": "success",
            "result": predict_household_power()
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Smart Meter forecasting
@app.get("/api/predict/smart-meter")
def smart_meter_prediction():
    try:
        return {
            "status": "success",
            "result": predict_smart_meter()
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Smart Meter anomaly detection
@app.get("/api/detect/smart-meter-anomaly")
def smart_meter_anomaly_detection():
    try:
        return {
            "status": "success",
            "result": detect_smart_meter_anomaly()
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
