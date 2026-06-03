"""
====================================================
TeleSentry AI
API Schemas
====================================================
"""

from pydantic import BaseModel


class PredictionRequest(BaseModel):

    avg_duration: float

    call_frequency: int

    unique_contacts: int

    avg_distance: float

    circle_diversity: int


class PredictionResponse(BaseModel):

    prediction: str

    fraud_probability: float

    risk_level: str
