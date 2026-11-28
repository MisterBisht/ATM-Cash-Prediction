"""
Prediction API for the Bhopal ATM cash demand model.

  GET  /health   -> {"status": "ok"}
  POST /predict  -> predicted withdrawal for one ATM-day

Run locally:  uvicorn app.main:app --reload   then open http://localhost:8000/docs
"""
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Re-use the SAME cleaning rules that were used for training,
# so the API and the model always agree on category names.
from src.atm_prediction.cleaning import (
    VALID_AREAS,
    VALID_ATM_TYPES,
    normalize_area,
    normalize_atm_type,
)

# The current @champion model, copied here by train.py / monitor.py
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
MODEL_NAME = "atm-cash-prediction"

FEATURE_COLUMNS = [
    "nearby_shops", "days_to_salary", "footfall_index", "distance_to_market_km",
    "avg_ticket_rs", "other_atms_1km", "atm_type", "area",
]


# ---------- JSON logging: one JSON line per event, printed to stdout ----------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        # extra fields passed with logger.info(..., extra={"data": {...}})
        if hasattr(record, "data"):
            entry.update(record.data)
        return json.dumps(entry)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("atm-api")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False


# ---------- Load the model once, when the server starts ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    logger.info("model loaded", extra={"data": {"model_path": str(MODEL_PATH)}})
    yield
    app.state.model = None


app = FastAPI(
    title="ATM Cash Prediction API",
    description="Predicts next-day ATM cash withdrawals for Bhopal Cooperative Bank",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- The request schema: bad input gets HTTP 422 automatically ----------
class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    # Client rule 1: more than 200 shops nearby is impossible
    nearby_shops: int = Field(..., ge=0, le=200)
    days_to_salary: int = Field(..., ge=0, le=31)
    footfall_index: float = Field(..., ge=0)
    distance_to_market_km: float = Field(..., ge=0)
    avg_ticket_rs: float = Field(..., ge=0)
    # Client rule 2: a negative ATM count is always a typing mistake
    other_atms_1km: int = Field(..., ge=0)
    atm_type: str
    area: str

    # Clean the text first ("sta." -> "standalone", "market" -> "Market"),
    # then reject anything the model has never seen.
    @field_validator("atm_type")
    @classmethod
    def check_atm_type(cls, value):
        value = normalize_atm_type(value)
        if value not in VALID_ATM_TYPES:
            raise ValueError(f"atm_type must be one of {sorted(VALID_ATM_TYPES)}")
        return value

    @field_validator("area")
    @classmethod
    def check_area(cls, value):
        value = normalize_area(value)
        if value not in VALID_AREAS:
            raise ValueError(f"area must be one of {sorted(VALID_AREAS)}")
        return value


@app.get("/")
def home():
    return {"message": "ATM Cash Prediction API is running", "model": MODEL_NAME}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    start = time.perf_counter()
    features = request.model_dump()

    try:
        input_data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        prediction = round(float(app.state.model.predict(input_data)[0]), 2)
    except Exception as e:
        logger.error("prediction failed", extra={"data": {"error": str(e)}})
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # One JSON log line per prediction (no personal data - only ATM features)
    logger.info("prediction", extra={"data": {
        "input": features,
        "prediction": prediction,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }})

    return {"predicted_withdrawal_thousand_rs": prediction, "unit": "thousand INR"}
