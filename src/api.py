from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class CustomerFeatures(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0.0, le=500.0)
    support_tickets: int = Field(..., ge=0, le=50)
    contract_type: Literal["Month-to-Month", "One-Year", "Two-Year"]
    payment_method: Literal["Electronic Check", "Credit Card", "Bank Transfer"]


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_tier: Literal["low", "medium", "high"]


def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model artifact missing. Run `python src/train.py` first.",
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    model = load_model()
    payload = pd.DataFrame([features.model_dump()])
    prob = float(model.predict_proba(payload)[0][1])
    pred = int(prob >= 0.5)
    tier = "high" if prob >= 0.7 else "medium" if prob >= 0.4 else "low"
    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        risk_tier=tier,
    )
