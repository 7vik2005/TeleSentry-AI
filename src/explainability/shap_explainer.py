"""
====================================================
TeleSentry AI
SHAP Explainability Engine
====================================================

Provides explainability for fraud predictions.

Generates:
- SHAP Summary Plot
- SHAP Bar Plot
- SHAP Waterfall Plot

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.logger import get_logger

from src.utils.constants import (
    TEST_DATA_PATH,
    MODEL_FEATURES,
    MODEL_DIR
)

logger = get_logger(__name__)


class SHAPExplainer:
    """
    Explain Random Forest predictions.
    """

    def __init__(self):

        logger.info(
            "Initializing SHAP Explainer..."
        )

        self.model = None
        self.explainer = None

    # ==========================================
    # LOAD MODEL
    # ==========================================

    def load_model(
        self
    ):
        """
        Load trained Random Forest.
        """

        logger.info(
            "Loading Random Forest..."
        )

        model_path = (
            MODEL_DIR /
            "random_forest.pkl"
        )

        self.model = joblib.load(
            model_path
        )

        logger.info(
            "Model loaded successfully."
        )

    # ==========================================
    # LOAD DATASET
    # ==========================================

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

    # ==========================================
    # PREPARE FEATURES
    # ==========================================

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

    # ==========================================
    # BUILD SHAP EXPLAINER
    # ==========================================

    def build_explainer(
        self
    ):
        """
        Create TreeExplainer.
        """

        logger.info(
            "Building SHAP explainer..."
        )

        self.explainer = (
            shap.TreeExplainer(
                self.model
            )
        )

        logger.info(
            "SHAP explainer ready."
        )
    # ==========================================
    # COMPUTE SHAP VALUES
    # ==========================================

    def compute_shap_values(
        self,
        X
    ):
        """
        Compute SHAP values.
        """

        logger.info(
            "Computing SHAP values..."
        )

        shap_values = (
            self.explainer.shap_values(X)
        )
        print("\nSHAP Shape:")

        try:
            print(shap_values.shape)
        except:
            print(type(shap_values))
        if isinstance(
    shap_values,
    list
):
            shap_values = shap_values[1]

            logger.info(
            "SHAP values generated."
        )

        return shap_values
    # ==========================================
    # SHAP SUMMARY PLOT
    # ==========================================

    def summary_plot(
        self,
        shap_values,
        X
    ):
        """
        Generate SHAP summary plot.
        """

        logger.info(
            "Generating SHAP summary plot..."
        )

        plt.figure()

        shap.summary_plot(
            shap_values,
            X,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            "reports/shap_summary.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "SHAP summary plot saved."
        )
    # ==========================================
    # SHAP BAR PLOT
    # ==========================================

    def bar_plot(
        self,
        shap_values,
        X
    ):
        """
        Global feature importance plot.
        """

        logger.info(
            "Generating SHAP bar plot..."
        )

        plt.figure()

        shap.summary_plot(
            shap_values,
            X,
            plot_type="bar",
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            "reports/shap_bar_plot.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "SHAP bar plot saved."
        )
    # ==========================================
    # TOP FEATURES
    # ==========================================

    def feature_importance_table(
        self,
        shap_values,
        X
    ):
        """
        Create SHAP importance table.
        """

        import numpy as np

        # Handle different SHAP versions

        if len(shap_values.shape) == 3:

            # Binary classification output
            shap_values = shap_values[:, :, 1]

        importance = np.abs(
            shap_values
        ).mean(axis=0)

        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "SHAP Importance": importance
        })

        importance_df = (
            importance_df
            .sort_values(
                by="SHAP Importance",
                ascending=False
            )
        )

        importance_df.to_csv(
            "reports/shap_feature_importance.csv",
            index=False
        )

        logger.info(
            "SHAP importance table saved."
        )

        return importance_df
    # ==========================================
    # WATERFALL PLOT
    # ==========================================

    def waterfall_plot(
        self,
        shap_values,
        X,
        sample_index=0
    ):
        """
        Generate waterfall plot for a single fraud prediction.
        """

        logger.info(
            "Generating SHAP waterfall plot..."
        )

        import numpy as np

        # Handle SHAP multi-class output

        if len(shap_values.shape) == 3:

            values = shap_values[
                sample_index,
                :,
                1
            ]

            base_value = (
                self.explainer.expected_value[1]
                if isinstance(
                    self.explainer.expected_value,
                    (list, np.ndarray)
                )
                else self.explainer.expected_value
            )

        else:

            values = shap_values[
                sample_index
            ]

            base_value = (
                self.explainer.expected_value
            )

        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=X.iloc[sample_index],
            feature_names=X.columns
        )

        shap.plots.waterfall(
            explanation,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            "reports/shap_waterfall.png",
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            "SHAP waterfall plot saved."
        )
    # ==========================================
    # FRAUD EXPLANATION
    # ==========================================

    def explain_prediction(
        self,
        shap_values,
        X,
        sample_index=0,
        top_n=5
    ):
        """
        Print top contributors.
        """

        if len(shap_values.shape) == 3:

            sample_shap = (
                shap_values[
                    sample_index,
                    :,
                    1
                ]
            )

        else:

            sample_shap = (
                shap_values[
                    sample_index
                ]
            )

        explanation_df = pd.DataFrame({
            "Feature":
                X.columns,

            "Contribution":
                sample_shap
        })

        explanation_df["Absolute"] = (
            explanation_df[
                "Contribution"
            ].abs()
        )

        explanation_df = (
            explanation_df
            .sort_values(
                by="Absolute",
                ascending=False
            )
        )

        print("\n")
        print("=" * 70)
        print("FRAUD PREDICTION EXPLANATION")
        print("=" * 70)

        print(
            explanation_df[
                [
                    "Feature",
                    "Contribution"
                ]
            ]
            .head(top_n)
        )

        print("=" * 70)

        return explanation_df
    # ==========================================
    # COMPLETE PIPELINE
    # ==========================================

    def run_pipeline(
        self
    ):
        """
        Execute explainability workflow.
        """

        logger.info(
            "Starting SHAP pipeline..."
        )

        self.load_model()

        df = self.load_dataset()

        X = self.prepare_features(
            df
        )

        self.build_explainer()

        shap_values = (
            self.compute_shap_values(
                X
            )
        )

        self.summary_plot(
            shap_values,
            X
        )

        self.bar_plot(
            shap_values,
            X
        )

        importance_df = (
            self.feature_importance_table(
                shap_values,
                X
            )
        )

        self.waterfall_plot(
            shap_values,
            X,
            sample_index=0
        )

        self.explain_prediction(
            shap_values,
            X,
            sample_index=0
        )

        logger.info(
            "SHAP pipeline completed."
        )

        return importance_df
# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    explainer = SHAPExplainer()

    importance_df = (
        explainer.run_pipeline()
    )

    print("\nTop SHAP Features:\n")

    print(
        importance_df.head(10)
    )


# ==========================================
# SCRIPT ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
