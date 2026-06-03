"""
====================================================
TeleSentry AI
Random Forest Fraud Classifier
====================================================

Supervised fraud classification model.

Uses:
- Engineered Features
- Rule Engine Features
- Ground Truth Labels

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.utils.logger import get_logger

from src.utils.constants import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    MODEL_FEATURES,
    RANDOM_STATE,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_SPLIT,
    MODEL_DIR
)

logger = get_logger(__name__)


class RandomForestFraudDetector:
    """
    Random Forest Fraud Classifier
    """

    def __init__(self):

        logger.info(
            "Initializing Random Forest..."
        )

        self.model = (
            RandomForestClassifier(
                n_estimators=RF_N_ESTIMATORS,
                max_depth=RF_MAX_DEPTH,
                min_samples_split=(
                    RF_MIN_SAMPLES_SPLIT
                ),
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )

    # ==================================================
    # LOAD DATASET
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
    # PREPARE FEATURES
    # ==================================================

    def prepare_features(
        self,
        df: pd.DataFrame
    ):
        """
        Extract model features.
        """

        logger.info(
            "Preparing model features..."
        )

        X = df[
            MODEL_FEATURES
        ].copy()

        return X

    # ==================================================
    # PREPARE TARGET
    # ==================================================

    def prepare_target(
        self,
        df: pd.DataFrame
    ):
        """
        Explicit target mapping.

        LEGITIMATE = 0
        FRAUD = 1
        """

        logger.info(
            "Preparing target labels..."
        )

        y = df["label"].map({
            "LEGITIMATE": 0,
            "FRAUD": 1
        })

        return y

    # ==================================================
    # TRAIN/TEST DATA
    # ==================================================

    def prepare_training_data(
        self
    ):
        """
        Load train and test datasets.
        """

        train_df = self.load_dataset(
            TRAIN_DATA_PATH
        )

        test_df = self.load_dataset(
            TEST_DATA_PATH
        )

        X_train = self.prepare_features(
            train_df
        )

        y_train = self.prepare_target(
            train_df
        )

        X_test = self.prepare_features(
            test_df
        )

        y_test = self.prepare_target(
            test_df
        )

        logger.info(
            "Training data prepared."
        )

        return (
            X_train,
            y_train,
            X_test,
            y_test
        )
    # ==================================================
    # TRAIN MODEL
    # ==================================================

    def train(
        self,
        X_train,
        y_train
    ):
        """
        Train Random Forest.
        """

        logger.info(
            "Training Random Forest..."
        )

        self.model.fit(
            X_train,
            y_train
        )

        logger.info(
            "Random Forest training completed."
        )

        return self.model

    # ==================================================
    # PREDICT
    # ==================================================

    def predict(
        self,
        X_test
    ):
        """
        Generate predictions.
        """

        logger.info(
            "Generating predictions..."
        )

        predictions = (
            self.model.predict(
                X_test
            )
        )

        return predictions

    # ==================================================
    # PREDICT PROBABILITY
    # ==================================================

    def predict_proba(
        self,
        X_test
    ):
        """
        Generate fraud probabilities.
        """

        logger.info(
            "Generating probabilities..."
        )

        probabilities = (
            self.model.predict_proba(
                X_test
            )[:, 1]
        )

        return probabilities

    # ==================================================
    # FEATURE IMPORTANCE
    # ==================================================

    def feature_importance(
        self,
        X_train
    ) -> pd.DataFrame:
        """
        Extract feature importance.
        """

        logger.info(
            "Computing feature importance..."
        )

        importance_df = pd.DataFrame({
            "Feature":
                X_train.columns,

            "Importance":
                self.model.feature_importances_
        })

        importance_df = (
            importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
        )

        return importance_df

    # ==================================================
    # SAVE MODEL
    # ==================================================

    def save_model(
        self
    ):
        """
        Save trained model.
        """

        model_path = (
            MODEL_DIR /
            "random_forest.pkl"
        )

        encoder_path = (
            MODEL_DIR /
            "label_encoder.pkl"
        )

        logger.info(
            "Saving Random Forest..."
        )

        joblib.dump(
            self.model,
            model_path
        )

        logger.info(
            "Model saved successfully."
        )

    # ==================================================
    # LOAD MODEL
    # ==================================================

    def load_model(
        self
    ):
        """
        Load trained model.
        """

        model_path = (
            MODEL_DIR /
            "random_forest.pkl"
        )

        encoder_path = (
            MODEL_DIR /
            "label_encoder.pkl"
        )

        self.model = joblib.load(
            model_path
        )

        logger.info(
            "Model loaded successfully."
        )
    # ==================================================
    # EVALUATION
    # ==================================================

    def evaluate(
        self,
        y_test,
        predictions,
        probabilities
    ):
        """
        Evaluate model performance.
        """

        logger.info(
            "Evaluating model..."
        )

        metrics = {
            "accuracy":
                accuracy_score(
                    y_test,
                    predictions
                ),

            "precision":
                precision_score(
                    y_test,
                    predictions
                ),

            "recall":
                recall_score(
                    y_test,
                    predictions
                ),

            "f1_score":
                f1_score(
                    y_test,
                    predictions
                ),

            "roc_auc":
                roc_auc_score(
                    y_test,
                    probabilities
                )
        }

        return metrics

    # ==================================================
    # CONFUSION MATRIX
    # ==================================================

    def generate_confusion_matrix(
        self,
        y_test,
        predictions
    ):
        """
        Generate confusion matrix.
        """

        return confusion_matrix(
            y_test,
            predictions
        )

    # ==================================================
    # CLASSIFICATION REPORT
    # ==================================================

    def generate_classification_report(
        self,
        y_test,
        predictions
    ):
        """
        Generate classification report.
        """

        return classification_report(
            y_test,
            predictions
        )

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    def display_results(
        self,
        metrics,
        confusion_mat,
        class_report
    ):
        """
        Print evaluation results.
        """

        print("\n")
        print("=" * 70)
        print("RANDOM FOREST EVALUATION")
        print("=" * 70)

        print(
            f"\nAccuracy  : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall    : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1 Score  : "
            f"{metrics['f1_score']:.4f}"
        )

        print(
            f"ROC AUC   : "
            f"{metrics['roc_auc']:.4f}"
        )

        print("\nConfusion Matrix")

        print(confusion_mat)

        print("\nClassification Report")

        print(class_report)

        print("=" * 70)
    # ==================================================
    # COMPLETE PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ):
        """
        Execute full Random Forest pipeline.
        """

        logger.info(
            "Starting Random Forest pipeline..."
        )

        (
            X_train,
            y_train,
            X_test,
            y_test
        ) = self.prepare_training_data()

        # Train
        self.train(
            X_train,
            y_train
        )

        # Predict
        predictions = (
            self.predict(
                X_test
            )
        )

        probabilities = (
            self.predict_proba(
                X_test
            )
        )

        # Metrics
        metrics = self.evaluate(
            y_test,
            predictions,
            probabilities
        )

        confusion_mat = (
            self.generate_confusion_matrix(
                y_test,
                predictions
            )
        )

        class_report = (
            self.generate_classification_report(
                y_test,
                predictions
            )
        )

        # Feature Importance
        importance_df = (
            self.feature_importance(
                X_train
            )
        )

        print(
            "\nTop 10 Features:"
        )

        print(
            importance_df.head(10)
        )

        # Save Model
        self.save_model()

        # Results
        self.display_results(
            metrics,
            confusion_mat,
            class_report
        )

        logger.info(
            "Random Forest pipeline completed."
        )

        return (
            metrics,
            importance_df
        )
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    detector = (
        RandomForestFraudDetector()
    )

    detector.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
