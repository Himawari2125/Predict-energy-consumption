
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import get_model_status
from backend.predictor import (
    predict_consumption,
    load_historical_data,
)

app = FastAPI(
    title="Predict Energy Consumption API",
    description=(
        "Machine learning API for household electricity "
        "consumption forecasting."
    ),
    version="1.0.0",
)

# Allow the React development server to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Predict Energy Consumption API",
        "documentation": "/docs",
        "status": "running",
    }


@app.get("/api/health")
def health():
    models = get_model_status()

    return {
        "status": "healthy" if all(models.values()) else "degraded",
        "message": "Energy prediction API is running",
        "models_loaded": models,
    }


@app.get("/api/horizons")
def available_horizons():
    return {
        "horizons": [
            {"id": "1min", "label": "Next 1 minute"},
            {"id": "1hour", "label": "Next 1 hour"},
            {"id": "24hours", "label": "Next 24 hours"},
        ]
    }


@app.get("/api/predict/{horizon}")
def get_prediction(horizon: str):
    try:
        return predict_consumption(horizon)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )


@app.get("/api/history")
def get_history(
    limit: int = Query(default=100, ge=1, le=5000),
):
    try:
        history = load_historical_data()

        selected = history.tail(limit).reset_index()

        records = [
            {
                "datetime": row["Datetime"].isoformat(),
                "consumption_kw": float(
                    row["Global_active_power"]
                ),
            }
            for _, row in selected.iterrows()
        ]

        return {
            "total_records": len(records),
            "records": records,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
