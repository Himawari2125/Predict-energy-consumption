
from pydantic import BaseModel
from typing import Dict, List


class HealthResponse(BaseModel):
    status: str
    message: str
    models_loaded: Dict[str, bool]


class PredictionResponse(BaseModel):
    horizon: str
    prediction_kw: float
    latest_consumption_kw: float
    persistence_prediction_kw: float
    last_observation: str
    model: str


class HistoricalRecord(BaseModel):
    datetime: str
    consumption_kw: float


class HistoricalResponse(BaseModel):
    total_records: int
    records: List[HistoricalRecord]
