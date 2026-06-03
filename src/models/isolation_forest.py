"""
====================================================
TeleSentry AI
Isolation Forest Fraud Detection Model
====================================================

Detects anomalous telecom behavior.

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    IsolationForest
)

from sklearn.preprocessing import (
    StandardScaler
)

from src.utils.logger import get_logger

from src.utils.constants import (
    RANDOM_STATE,
    MODEL_DIR,
    ISOLATION_FOREST_MODEL,
    SCALER_PATH,
    MODEL_FEATURES,
    IF_N_ESTIMATORS,
    IF_CONTAMINATION,
    IF_MAX_SAMPLES,
    TRAIN_DATA_PATH
)

logger = get_logger(__name__)


class IsolationForestFraudDetector:
    """
    Isolation Forest Fraud Detector
    """

    def __init__(self):

        logger.info(
            "Initializing Isolation Forest..."
        )

        self.scaler = StandardScaler()

        self.model = IsolationForest(
            n_estimators=IF_N_ESTIMATORS,
            contamination=IF_CONTAMINATION,
            max_samples=IF_MAX_SAMPLES,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    # ==================================================
    # LOAD DATA
    # ==================================================

    def load_dataset(
        self,
        dataset_path
    ) -> pd.DataFrame:
        """
        Load dataset.
        """

        logger.info(
            f"Loading dataset: {dataset_path}"
        )

        df = pd.read_csv(
            dataset_path
        )

        logger.info(
            f"Dataset Shape: {df.shape}"
        )

        return df

    # ==================================================
    # FEATURE EXTRACTION
    # ==================================================

    def prepare_features(
        self,
        df: pd.DataFrame
    ):
        """
        Extract ML features.
        """

        logger.info(
            "Preparing model features..."
        )

        X = df[MODEL_FEATURES].copy()

        return X

    # ==================================================
    # FEATURE SCALING
    # ==================================================

    def scale_features(
        self,
        X
    ):
        """
        Standardize features.
        """

        logger.info(
            "Scaling features..."
        )

        X_scaled = (
            self.scaler.fit_transform(X)
        )

        return X_scaled
    # ==================================================
    # TRAIN MODEL
    # ==================================================

    def train(
        self,
        X_scaled
    ):
        """
        Train Isolation Forest model.
        """

        logger.info(
            "Training Isolation Forest..."
        )

        self.model.fit(
            X_scaled
        )

        logger.info(
            "Isolation Forest training completed."
        )

        return self.model

    # ==================================================
    # PREDICT ANOMALIES
    # ==================================================

    def predict(
        self,
        X_scaled
    ):
        """
        Generate anomaly predictions.

        Output:
        -------
        1  -> Normal
        -1 -> Anomaly
        """

        logger.info(
            "Generating predictions..."
        )

        predictions = (
            self.model.predict(
                X_scaled
            )
        )

        return predictions

    # ==================================================
    # CONVERT TO FRAUD LABELS
    # ==================================================

    def convert_predictions(
        self,
        predictions
    ):
        """
        Convert Isolation Forest output.

        Isolation Forest:
            1  = Normal
           -1  = Anomaly

        Converted:
            0 = Legitimate
            1 = Fraud
        """

        fraud_predictions = np.where(
            predictions == -1,
            1,
            0
        )

        return fraud_predictions

    # ==================================================
    # ANOMALY SCORES
    # ==================================================

    def anomaly_scores(
        self,
        X_scaled
    ):
        """
        Compute anomaly score.

        Lower score = More anomalous.
        """

        logger.info(
            "Computing anomaly scores..."
        )

        scores = (
            self.model.decision_function(
                X_scaled
            )
        )

        return scores

    # ==================================================
    # ADD RESULTS TO DATAFRAME
    # ==================================================

    def attach_predictions(
        self,
        df: pd.DataFrame,
        predictions,
        scores
    ) -> pd.DataFrame:
        """
        Add model outputs to dataset.
        """

        df = df.copy()

        df["if_prediction"] = predictions

        df["if_anomaly_score"] = scores

        return df

    # ==================================================
    # SAVE MODEL
    # ==================================================

    def save_model(
        self
    ):
        """
        Save trained model and scaler.
        """

        logger.info(
            "Saving Isolation Forest..."
        )

        joblib.dump(
            self.model,
            ISOLATION_FOREST_MODEL
        )

        joblib.dump(
            self.scaler,
            SCALER_PATH
        )

        logger.info(
            "Model artifacts saved successfully."
        )

    # ==================================================
    # LOAD MODEL
    # ==================================================

    def load_model(
        self
    ):
        """
        Load saved model artifacts.
        """

        logger.info(
            "Loading Isolation Forest..."
        )

        self.model = joblib.load(
            ISOLATION_FOREST_MODEL
        )

        self.scaler = joblib.load(
            SCALER_PATH
        )

        logger.info(
            "Model loaded successfully."
        )
    # ==================================================
    # TRAINING PIPELINE
    # ==================================================

    def run_pipeline(
        self,
        dataset_path=TRAIN_DATA_PATH
    ):
        """
        Complete Isolation Forest pipeline.
        """

        logger.info(
            "Starting Isolation Forest pipeline..."
        )

        # ------------------------------------------
        # Load Data
        # ------------------------------------------

        df = self.load_dataset(
            dataset_path
        )

        # ------------------------------------------
        # Features
        # ------------------------------------------

        X = self.prepare_features(
            df
        )

        # ------------------------------------------
        # Scaling
        # ------------------------------------------

        X_scaled = self.scale_features(
            X
        )

        # ------------------------------------------
        # Training
        # ------------------------------------------

        self.train(
            X_scaled
        )

        # ------------------------------------------
        # Predictions
        # ------------------------------------------

        raw_predictions = (
            self.predict(
                X_scaled
            )
        )

        fraud_predictions = (
            self.convert_predictions(
                raw_predictions
            )
        )

        scores = (
            self.anomaly_scores(
                X_scaled
            )
        )

        # ------------------------------------------
        # Attach Results
        # ------------------------------------------

        df = self.attach_predictions(
            df,
            fraud_predictions,
            scores
        )

        # ------------------------------------------
        # Save Model
        # ------------------------------------------

        self.save_model()

        logger.info(
            "Isolation Forest pipeline completed."
        )

        return df
    # ==================================================
    # PREDICTION SUMMARY
    # ==================================================

    def prediction_summary(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Display model prediction summary.
        """

        print("\n")
        print("=" * 70)
        print("ISOLATION FOREST SUMMARY")
        print("=" * 70)

        fraud_count = (
            df["if_prediction"]
            .sum()
        )

        legit_count = (
            len(df)
            - fraud_count
        )

        print(
            f"\nFraud Predictions: "
            f"{fraud_count:,}"
        )

        print(
            f"Legitimate Predictions: "
            f"{legit_count:,}"
        )

        print(
            f"\nFraud Percentage: "
            f"{(fraud_count / len(df))*100:.2f}%"
        )

        print("=" * 70)
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    detector = (
        IsolationForestFraudDetector()
    )

    df = detector.run_pipeline()

    detector.prediction_summary(
        df
    )

    print("\nSample Predictions:")

    print(
        df[
            [
                "if_prediction",
                "if_anomaly_score"
            ]
        ]
        .head()
    )


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
