"""
====================================================
TeleSentry AI
Prediction Utility
====================================================
"""

import joblib
import pandas as pd

from pathlib import Path


class FraudPredictor:

    def __init__(self):

        model_path = (
            Path("saved_models")
            / "random_forest.pkl"
        )

        self.model = joblib.load(
            model_path
        )

    # ==========================================
    # FEATURE ENGINEERING
    # ==========================================

    def build_features(
        self,
        avg_duration,
        call_frequency,
        unique_contacts,
        avg_distance,
        circle_diversity
    ):

        call_intensity = (
            call_frequency *
            avg_duration
        )

        distance_per_call = (
            avg_distance /
            max(call_frequency, 1)
        )

        contact_circle_ratio = (
            unique_contacts /
            max(circle_diversity, 1)
        )

        high_freq_long_distance = int(
            call_frequency > 100
            and
            avg_distance > 100
        )

        delivery_pattern = int(
            call_frequency > 40
            and
            unique_contacts > 30
        )

        delivery_partner = int(
            delivery_pattern
        )

        business_user = int(
            unique_contacts > 80
        )

        traveler = int(
            avg_distance > 150
            and
            circle_diversity > 3
        )

        digital_arrest = int(
            avg_duration < 15
            and
            avg_distance > 300
        )

        mass_calling = int(
            call_frequency > 200
        )

        long_distance_scam = int(
            avg_distance > 250
        )

        return pd.DataFrame([{
            "avgDuration": avg_duration,
            "callFrequency": call_frequency,
            "uniqueContacts": unique_contacts,
            "avgCallDistance": avg_distance,
            "circleDiversity": circle_diversity,
            "call_intensity": call_intensity,
            "distance_per_call": distance_per_call,
            "contact_circle_ratio": contact_circle_ratio,
            "high_freq_long_distance": high_freq_long_distance,
            "delivery_pattern": delivery_pattern,
            "delivery_partner": delivery_partner,
            "business_user": business_user,
            "traveler": traveler,
            "digital_arrest": digital_arrest,
            "mass_calling": mass_calling,
            "long_distance_scam": long_distance_scam
        }])

    # ==========================================
    # PREDICT
    # ==========================================

    def predict(
        self,
        avg_duration,
        call_frequency,
        unique_contacts,
        avg_distance,
        circle_diversity
    ):

        features = self.build_features(
            avg_duration,
            call_frequency,
            unique_contacts,
            avg_distance,
            circle_diversity
        )

        prediction = (
            self.model.predict(
                features
            )[0]
        )

        probability = (
            self.model.predict_proba(
                features
            )[0][1]
        )

        return {
            "prediction": int(prediction),
            "fraud_probability": float(probability)
        }
