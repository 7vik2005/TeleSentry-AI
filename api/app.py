"""
====================================================
TeleSentry AI
FastAPI Backend
====================================================
"""

from fastapi import FastAPI

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)

from api.predictor import (
    FraudPredictor
)

# ==================================================
# APP
# ==================================================

app = FastAPI(
    title="TeleSentry AI",
    description="Telecom Fraud Detection API",
    version="1.0.0"
)

predictor = FraudPredictor()

# ==================================================
# ROOT
# ==================================================

@app.get("/")
def root():

    return {
        "project": "TeleSentry AI",
        "status": "running"
    }

# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }

# ==================================================
# PREDICT
# ==================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    request: PredictionRequest
):

    prediction, probability = (
        predictor.predict(
            avg_duration=request.avg_duration,
            call_frequency=request.call_frequency,
            unique_contacts=request.unique_contacts,
            avg_distance=request.avg_distance,
            circle_diversity=request.circle_diversity
        )
    )

    if probability >= 0.80:

        risk_level = "CRITICAL"

    elif probability >= 0.60:

        risk_level = "HIGH"

    elif probability >= 0.30:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"

    return PredictionResponse(
        prediction=(
            "FRAUD"
            if prediction == 1
            else "LEGITIMATE"
        ),
        fraud_probability=round(
            float(probability),
            4
        ),
        risk_level=risk_level
    )
