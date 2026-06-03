"""
====================================================
TeleSentry AI
Model Evaluation Module
====================================================

Evaluates trained fraud detection models.

Generates:
- Confusion Matrix
- ROC Curve
- Precision Recall Curve
- Feature Importance
- Evaluation Reports

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc,
    classification_report
)

from src.utils.logger import get_logger

from src.utils.constants import (
    TEST_DATA_PATH,
    MODEL_FEATURES,
    MODEL_DIR
)

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Evaluate trained models.
    """

    def __init__(self):

        logger.info(
            "Initializing ModelEvaluator..."
        )

        self.model = None

    # ==================================================
    # LOAD MODEL
    # ==================================================

    def load_random_forest(
        self
    ):
        """
        Load trained Random Forest model.
        """

        model_path = (
            MODEL_DIR /
            "random_forest.pkl"
        )

        logger.info(
            "Loading Random Forest..."
        )

        self.model = joblib.load(
            model_path
        )

        logger.info(
            "Random Forest loaded."
        )

    # ==================================================
    # LOAD DATASET
    # ==================================================

    def load_dataset(
        self
    ):
        """
        Load test dataset.
        """

        logger.info(
            "Loading test dataset..."
        )

        df = pd.read_csv(
            TEST_DATA_PATH
        )

        return df

    # ==================================================
    # PREPARE FEATURES
    # ==================================================

    def prepare_features(
        self,
        df
    ):
        """
        Extract model features.
        """

        X = df[
            MODEL_FEATURES
        ].copy()

        return X

    # ==================================================
    # PREPARE TARGET
    # ==================================================

    def prepare_target(
        self,
        df
    ):
        """
        Prepare target labels.
        """

        y = df["label"].map({
            "LEGITIMATE": 0,
            "FRAUD": 1
        })

        return y

    # ==================================================
    # GENERATE PREDICTIONS
    # ==================================================

    def generate_predictions(
        self,
        X
    ):
        """
        Generate predictions and probabilities.
        """

        predictions = (
            self.model.predict(X)
        )

        probabilities = (
            self.model.predict_proba(X)
        )[:, 1]

        return (
            predictions,
            probabilities
        )
    # ==================================================
    # CONFUSION MATRIX
    # ==================================================

    def plot_confusion_matrix(
        self,
        y_true,
        y_pred
    ):
        """
        Generate confusion matrix plot.
        """

        logger.info(
            "Generating confusion matrix..."
        )

        cm = confusion_matrix(
            y_true,
            y_pred
        )

        plt.figure(
            figsize=(6, 5)
        )

        plt.imshow(
            cm,
            interpolation="nearest"
        )

        plt.title(
            "Random Forest Confusion Matrix"
        )

        plt.colorbar()

        plt.xticks(
            [0, 1],
            [
                "LEGITIMATE",
                "FRAUD"
            ]
        )

        plt.yticks(
            [0, 1],
            [
                "LEGITIMATE",
                "FRAUD"
            ]
        )

        plt.xlabel(
            "Predicted"
        )

        plt.ylabel(
            "Actual"
        )

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):

                plt.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

        plt.tight_layout()

        plt.savefig(
            "reports/confusion_matrix.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "Confusion matrix saved."
        )
    # ==================================================
    # ROC CURVE
    # ==================================================

    def plot_roc_curve(
        self,
        y_true,
        probabilities
    ):
        """
        Generate ROC Curve.
        """

        logger.info(
            "Generating ROC Curve..."
        )

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.figure(
            figsize=(8, 6)
        )

        plt.plot(
            fpr,
            tpr,
            label=f"AUC = {roc_auc:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1]
        )

        plt.xlabel(
            "False Positive Rate"
        )

        plt.ylabel(
            "True Positive Rate"
        )

        plt.title(
            "ROC Curve"
        )

        plt.legend()

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            "reports/roc_curve.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "ROC Curve saved."
        )
    # ==================================================
    # PRECISION RECALL CURVE
    # ==================================================

    def plot_precision_recall_curve(
        self,
        y_true,
        probabilities
    ):
        """
        Generate Precision Recall Curve.
        """

        logger.info(
            "Generating Precision Recall Curve..."
        )

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                probabilities
            )
        )

        plt.figure(
            figsize=(8, 6)
        )

        plt.plot(
            recall,
            precision
        )

        plt.xlabel(
            "Recall"
        )

        plt.ylabel(
            "Precision"
        )

        plt.title(
            "Precision Recall Curve"
        )

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            "reports/precision_recall_curve.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "Precision Recall Curve saved."
        )
    # ==================================================
    # CLASSIFICATION REPORT
    # ==================================================

    def generate_report(
        self,
        y_true,
        y_pred
    ):
        """
        Generate classification report.
        """

        logger.info(
            "Generating classification report..."
        )

        report = classification_report(
            y_true,
            y_pred,
            output_dict=True
        )

        report_df = pd.DataFrame(
            report
        ).transpose()

        report_df.to_csv(
            "reports/evaluation_report.csv"
        )

        logger.info(
            "Evaluation report saved."
        )

        return report_df
    # ==================================================
    # FEATURE IMPORTANCE
    # ==================================================

    def plot_feature_importance(
        self
    ):
        """
        Plot Random Forest feature importance.
        """

        logger.info(
            "Generating feature importance..."
        )

        importance_df = pd.DataFrame({
            "Feature":
                MODEL_FEATURES,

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

        plt.figure(
            figsize=(10, 7)
        )

        plt.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        plt.title(
            "Random Forest Feature Importance"
        )

        plt.tight_layout()

        plt.savefig(
            "reports/feature_importance.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "Feature importance saved."
        )

        return importance_df
    # ==================================================
    # COMPLETE EVALUATION PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ):
        """
        Execute full evaluation.
        """

        logger.info(
            "Starting evaluation..."
        )

        self.load_random_forest()

        df = self.load_dataset()

        X = self.prepare_features(
            df
        )

        y = self.prepare_target(
            df
        )

        (
            predictions,
            probabilities
        ) = self.generate_predictions(
            X
        )

        self.plot_confusion_matrix(
            y,
            predictions
        )

        self.plot_roc_curve(
            y,
            probabilities
        )

        self.plot_precision_recall_curve(
            y,
            probabilities
        )

        importance_df = (
            self.plot_feature_importance()
        )

        report_df = (
            self.generate_report(
                y,
                predictions
            )
        )

        logger.info(
            "Evaluation completed."
        )

        return (
            importance_df,
            report_df
        )
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    evaluator = (
        ModelEvaluator()
    )

    evaluator.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
