"""
====================================================
TeleSentry AI
Model Training Orchestrator
====================================================

Trains and compares all fraud detection models.

Models:
1. Isolation Forest
2. Random Forest

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import pandas as pd

from src.utils.logger import get_logger

from src.models.isolation_forest import (
    IsolationForestFraudDetector
)

from src.models.random_forest import (
    RandomForestFraudDetector
)

logger = get_logger(__name__)


class ModelTrainer:
    """
    Centralized model trainer.
    """

    def __init__(self):

        logger.info(
            "Initializing ModelTrainer..."
        )

        self.results = []

    # ==================================================
    # STORE RESULTS
    # ==================================================

    def add_result(
        self,
        model_name,
        metrics
    ):
        """
        Store model metrics.
        """

        result = {
            "Model": model_name
        }

        result.update(metrics)

        self.results.append(
            result
        )

    # ==================================================
    # RESULTS DATAFRAME
    # ==================================================

    def results_dataframe(
        self
    ) -> pd.DataFrame:
        """
        Convert results to dataframe.
        """

        return pd.DataFrame(
            self.results
        )
    # ==================================================
    # TRAIN ISOLATION FOREST
    # ==================================================

    def train_isolation_forest(
        self
    ):
        """
        Train Isolation Forest model.
        """

        logger.info(
            "Training Isolation Forest..."
        )

        detector = (
            IsolationForestFraudDetector()
        )

        df = detector.run_pipeline()

        fraud_predictions = (
            df["if_prediction"]
            .sum()
        )

        fraud_percentage = (
            fraud_predictions /
            len(df)
        ) * 100

        metrics = {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "fraud_percentage":
                fraud_percentage
        }

        self.add_result(
            "Isolation Forest",
            metrics
        )

        logger.info(
            "Isolation Forest completed."
        )

    # ==================================================
    # TRAIN RANDOM FOREST
    # ==================================================

    def train_random_forest(
        self
    ):
        """
        Train Random Forest model.
        """

        logger.info(
            "Training Random Forest..."
        )

        detector = (
            RandomForestFraudDetector()
        )

        (
            metrics,
            importance_df
        ) = detector.run_pipeline()

        self.add_result(
            "Random Forest",
            metrics
        )

        logger.info(
            "Random Forest completed."
        )

        return importance_df

    # ==================================================
    # TRAIN ALL MODELS
    # ==================================================

    def train_all_models(
        self
    ):
        """
        Execute all model training.
        """

        logger.info(
            "Starting model training..."
        )

        self.train_isolation_forest()

        importance_df = (
            self.train_random_forest()
        )

        logger.info(
            "All models completed."
        )

        return importance_df
    # ==================================================
    # LEADERBOARD
    # ==================================================

    def generate_leaderboard(
        self
    ) -> pd.DataFrame:
        """
        Generate model leaderboard.
        """

        logger.info(
            "Generating leaderboard..."
        )

        leaderboard = (
            self.results_dataframe()
        )

        if "f1_score" in leaderboard.columns:

            leaderboard = (
                leaderboard
                .sort_values(
                    by="f1_score",
                    ascending=False,
                    na_position="last"
                )
            )

        return leaderboard

    # ==================================================
    # BEST MODEL
    # ==================================================

    def best_model(
        self,
        leaderboard: pd.DataFrame
    ):
        """
        Select best performing model.
        """

        supervised_models = (
            leaderboard[
                leaderboard["f1_score"]
                .notna()
            ]
        )

        if len(
            supervised_models
        ) == 0:

            return None

        return (
            supervised_models
            .iloc[0]["Model"]
        )

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    def display_results(
        self,
        leaderboard,
        best_model
    ):
        """
        Display comparison results.
        """

        print("\n")
        print("=" * 80)
        print("TELESENTRY AI MODEL LEADERBOARD")
        print("=" * 80)

        print(
            leaderboard
        )

        print("\n")

        print(
            f"Best Model: "
            f"{best_model}"
        )

        print("=" * 80)

    # ==================================================
    # SAVE REPORT
    # ==================================================

    def save_report(
        self,
        leaderboard
    ):
        """
        Save leaderboard report.
        """

        report_path = (
            "reports/model_comparison.csv"
        )

        leaderboard.to_csv(
            report_path,
            index=False
        )

        logger.info(
            f"Report saved to "
            f"{report_path}"
        )
    # ==================================================
    # COMPLETE TRAINING PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ):
        """
        Execute complete model pipeline.
        """

        importance_df = (
            self.train_all_models()
        )

        leaderboard = (
            self.generate_leaderboard()
        )

        best_model = (
            self.best_model(
                leaderboard
            )
        )

        self.display_results(
            leaderboard,
            best_model
        )

        self.save_report(
            leaderboard
        )

        return (
            leaderboard,
            importance_df
        )
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    trainer = ModelTrainer()

    trainer.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
