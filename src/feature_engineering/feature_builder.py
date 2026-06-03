"""
====================================================
TeleSentry AI
Feature Engineering Pipeline
====================================================

Creates advanced fraud detection features
from raw telecom usage data.

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import pandas as pd
import numpy as np

from src.utils.logger import get_logger

from src.utils.constants import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VALIDATION_DATA_PATH,
    HIGH_DISTANCE_THRESHOLD,
    HIGH_FREQUENCY_THRESHOLD,
    DELIVERY_CALL_THRESHOLD,
    DELIVERY_DISTANCE_THRESHOLD
)

logger = get_logger(__name__)


class FeatureBuilder:
    """
    Feature Engineering Pipeline
    """

    def __init__(self):

        logger.info(
            "FeatureBuilder initialized."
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
            f"Dataset shape: {df.shape}"
        )

        return df

    # ==================================================
    # FEATURE 1
    # CALL INTENSITY
    # ==================================================

    def create_call_intensity(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Call Intensity

        Measures how many calls
        occur per second of duration.

        High values often indicate:
        - Spam calling
        - Robocalls
        - Scam campaigns
        """

        logger.info(
            "Creating call_intensity..."
        )

        df["call_intensity"] = (
            df["callFrequency"]
            /
            (
                df["avgDuration"]
                + 1e-6
            )
        )

        return df

    # ==================================================
    # FEATURE 2
    # DISTANCE PER CALL
    # ==================================================

    def create_distance_per_call(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Average distance covered
        per call.

        Useful for identifying
        geographically distributed
        fraud operations.
        """

        logger.info(
            "Creating distance_per_call..."
        )

        df["distance_per_call"] = (
            df["avgCallDistance"]
            /
            (
                df["callFrequency"]
                + 1e-6
            )
        )

        return df

    # ==================================================
    # FEATURE 3
    # CONTACT CIRCLE RATIO
    # ==================================================

    def create_contact_circle_ratio(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Contacts per telecom circle.

        Helps identify
        concentrated scam campaigns.
        """

        logger.info(
            "Creating contact_circle_ratio..."
        )

        df["contact_circle_ratio"] = (
            df["uniqueContacts"]
            /
            (
                df["circleDiversity"]
                + 1
            )
        )

        return df
    # ==================================================
    # FEATURE 4
    # HIGH FREQUENCY LONG DISTANCE
    # ==================================================

    def create_high_freq_long_distance(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Binary fraud indicator.

        Flags users who exhibit:

        - High call frequency
        - Long distance calling

        These patterns are commonly
        observed in scam operations.
        """

        logger.info(
            "Creating high_freq_long_distance..."
        )

        df["high_freq_long_distance"] = np.where(
            (
                df["callFrequency"]
                > HIGH_FREQUENCY_THRESHOLD
            )
            &
            (
                df["avgCallDistance"]
                > HIGH_DISTANCE_THRESHOLD
            ),
            1,
            0
        )

        return df

    # ==================================================
    # FEATURE 5
    # DELIVERY PATTERN
    # ==================================================

    def create_delivery_pattern(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Delivery partner pattern flag.

        Used later by the Rule Engine
        to reduce false positives.
        """

        logger.info(
            "Creating delivery_pattern..."
        )

        df["delivery_pattern"] = np.where(
            (
                df["callFrequency"]
                > DELIVERY_CALL_THRESHOLD
            )
            &
            (
                df["avgCallDistance"]
                < DELIVERY_DISTANCE_THRESHOLD
            ),
            1,
            0
        )

        return df

    # ==================================================
    # FEATURE SUMMARY
    # ==================================================

    def feature_summary(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Display engineered feature summary.
        """

        engineered_features = [
            "call_intensity",
            "distance_per_call",
            "contact_circle_ratio",
            "high_freq_long_distance",
            "delivery_pattern"
        ]

        print("\n" + "=" * 70)
        print("ENGINEERED FEATURE SUMMARY")
        print("=" * 70)

        for feature in engineered_features:

            print(f"\n{feature}")

            print(
                f"Min : {df[feature].min():.4f}"
            )

            print(
                f"Max : {df[feature].max():.4f}"
            )

            print(
                f"Mean: {df[feature].mean():.4f}"
            )

        print("=" * 70)

    # ==================================================
    # BUILD ALL FEATURES
    # ==================================================

    def build_features(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Execute complete feature pipeline.
        """

        logger.info(
            "Starting feature engineering..."
        )

        df = self.create_call_intensity(df)

        df = self.create_distance_per_call(df)

        df = self.create_contact_circle_ratio(df)

        df = self.create_high_freq_long_distance(df)

        df = self.create_delivery_pattern(df)

        logger.info(
            "Feature engineering completed."
        )

        return df
    # ==================================================
    # SAVE DATASET
    # ==================================================

    def save_dataset(
        self,
        df: pd.DataFrame,
        output_path
    ) -> None:
        """
        Save engineered dataset.
        """

        logger.info(
            f"Saving dataset to {output_path}"
        )

        df.to_csv(
            output_path,
            index=False
        )

        logger.info(
            "Dataset saved successfully."
        )

    # ==================================================
    # PROCESS SINGLE DATASET
    # ==================================================

    def process_dataset(
        self,
        input_path,
        output_path,
        dataset_name: str
    ) -> pd.DataFrame:
        """
        Process a single dataset.
        """

        logger.info(
            f"Processing {dataset_name} dataset..."
        )

        df = self.load_dataset(
            input_path
        )

        df = self.build_features(
            df
        )

        self.feature_summary(
            df
        )

        self.save_dataset(
            df,
            output_path
        )

        logger.info(
            f"{dataset_name} dataset completed."
        )

        return df

    # ==================================================
    # COMPLETE FEATURE PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ):
        """
        Process train, validation,
        and test datasets.
        """

        logger.info(
            "Starting feature engineering pipeline..."
        )

        train_df = self.process_dataset(
            TRAIN_DATA_PATH,
            TRAIN_DATA_PATH,
            "TRAIN"
        )

        validation_df = self.process_dataset(
            VALIDATION_DATA_PATH,
            VALIDATION_DATA_PATH,
            "VALIDATION"
        )

        test_df = self.process_dataset(
            TEST_DATA_PATH,
            TEST_DATA_PATH,
            "TEST"
        )

        logger.info(
            "Feature engineering pipeline completed."
        )

        return (
            train_df,
            validation_df,
            test_df
        )
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    builder = FeatureBuilder()

    builder.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
