"""
====================================================
TeleSentry AI
Master Dataset Generator
====================================================

Creates the complete synthetic telecom dataset
for fraud detection model training.

Workflow
--------
1. Generate profile datasets
2. Merge datasets
3. Enrich telecom metadata
4. Create train-ready dataset
5. Save dataset
6. Generate summary statistics

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

from pathlib import Path

import pandas as pd
import numpy as np

from src.data_generation.profiles import (
    TelecomProfileGenerator
)

from src.utils.logger import get_logger

from src.utils.constants import (
    GENERATED_DATASET_PATH,
    SYNTHETIC_DATA_DIR,
    REQUIRED_DIRECTORIES,
    RANDOM_STATE,
    DEFAULT_DELIVERY_SAMPLES,
    DEFAULT_REGULAR_SAMPLES,
    DEFAULT_BUSINESS_SAMPLES,
    DEFAULT_TRAVELING_SAMPLES,
    DEFAULT_DIGITAL_ARREST_SAMPLES,
    DEFAULT_TRADITIONAL_SCAMMER_SAMPLES,
    DEFAULT_LOW_VOLUME_SCAMMER_SAMPLES
)

logger = get_logger(__name__)


class TelecomDatasetGenerator:
    """
    Master Telecom Dataset Generator

    Responsible for creating
    complete fraud detection datasets.
    """

    def __init__(self):

        logger.info(
            "Initializing TelecomDatasetGenerator..."
        )

        self.profile_generator = (
            TelecomProfileGenerator()
        )

        self._create_directories()

    # ==================================================
    # DIRECTORY CREATION
    # ==================================================

    def _create_directories(self):
        """
        Create project directories
        if they do not exist.
        """

        for directory in REQUIRED_DIRECTORIES:

            Path(directory).mkdir(
                parents=True,
                exist_ok=True
            )

        logger.info(
            "Project directories validated."
        )

    # ==================================================
    # DATASET SUMMARY
    # ==================================================

    def dataset_summary(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Display dataset statistics.
        """

        logger.info(
            "Generating dataset summary..."
        )

        print("\n" + "=" * 60)
        print("TELESENTRY AI DATASET SUMMARY")
        print("=" * 60)

        print(
            f"\nTotal Records: {len(df):,}"
        )

        print(
            f"Total Columns: {df.shape[1]}"
        )

        print("\nLabel Distribution:")
        print(
            df["label"]
            .value_counts()
        )

        print("\nUser Type Distribution:")
        print(
            df["userType"]
            .value_counts()
        )

        print("\nDataset Shape:")
        print(df.shape)

        print("=" * 60)

    # ==================================================
    # FRAUD RATIO
    # ==================================================

    def calculate_fraud_ratio(
        self,
        df: pd.DataFrame
    ) -> float:
        """
        Calculate fraud percentage.
        """

        fraud_count = (
            df["label"] == "FRAUD"
        ).sum()

        total_count = len(df)

        fraud_ratio = (
            fraud_count / total_count
        ) * 100

        return round(
            fraud_ratio,
            2
        )
    # ==================================================
    # GENERATE COMPLETE DATASET
    # ==================================================

    def generate_dataset(
        self,
        delivery_samples: int = DEFAULT_DELIVERY_SAMPLES,
        regular_samples: int = DEFAULT_REGULAR_SAMPLES,
        business_samples: int = DEFAULT_BUSINESS_SAMPLES,
        traveling_samples: int = DEFAULT_TRAVELING_SAMPLES,
        digital_arrest_samples: int = DEFAULT_DIGITAL_ARREST_SAMPLES,
        traditional_scammer_samples: int = DEFAULT_TRADITIONAL_SCAMMER_SAMPLES,
        low_volume_scammer_samples: int = DEFAULT_LOW_VOLUME_SCAMMER_SAMPLES
    ) -> pd.DataFrame:
        """
        Generate the complete telecom fraud dataset.

        Returns
        -------
        pd.DataFrame
            Combined telecom dataset
        """

        logger.info(
            "Starting telecom dataset generation..."
        )

        print("\n" + "=" * 60)
        print("Generating Legitimate User Profiles")
        print("=" * 60)

        # =============================================
        # LEGITIMATE USERS
        # =============================================

        delivery_df = (
            self.profile_generator
            .generate_delivery_partners(
                delivery_samples
            )
        )

        regular_df = (
            self.profile_generator
            .generate_regular_users(
                regular_samples
            )
        )

        business_df = (
            self.profile_generator
            .generate_business_users(
                business_samples
            )
        )

        traveling_df = (
            self.profile_generator
            .generate_traveling_professionals(
                traveling_samples
            )
        )

        print("\n" + "=" * 60)
        print("Generating Fraud User Profiles")
        print("=" * 60)

        # =============================================
        # FRAUD USERS
        # =============================================

        digital_arrest_df = (
            self.profile_generator
            .generate_digital_arrest_bots(
                digital_arrest_samples
            )
        )

        traditional_scammer_df = (
            self.profile_generator
            .generate_traditional_scammers(
                traditional_scammer_samples
            )
        )

        low_volume_scammer_df = (
            self.profile_generator
            .generate_low_volume_scammers(
                low_volume_scammer_samples
            )
        )

        logger.info(
            "All profile datasets generated."
        )

        # =============================================
        # COMBINE DATASETS
        # =============================================

        dataset = pd.concat(
            [
                delivery_df,
                regular_df,
                business_df,
                traveling_df,
                digital_arrest_df,
                traditional_scammer_df,
                low_volume_scammer_df
            ],
            ignore_index=True
        )

        logger.info(
            f"Combined dataset shape: {dataset.shape}"
        )

        # =============================================
        # TELECOM ENRICHMENT
        # =============================================

        dataset = (
            self.profile_generator
            .enrich_dataset(
                dataset
            )
        )

        logger.info(
            "Telecom metadata enrichment completed."
        )

        # =============================================
        # SHUFFLE DATASET
        # =============================================

        dataset = dataset.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        logger.info(
            "Dataset shuffled successfully."
        )

        return dataset
    # ==================================================
    # DATASET VALIDATION
    # ==================================================

    def validate_dataset(
        self,
        df: pd.DataFrame
    ) -> bool:
        """
        Validate generated dataset.

        Checks:
        --------
        1. Missing values
        2. Duplicate phone numbers
        3. Empty dataset
        """

        logger.info(
            "Validating dataset..."
        )

        if len(df) == 0:
            logger.error(
                "Dataset is empty."
            )
            return False

        missing_values = (
            df.isnull()
            .sum()
            .sum()
        )

        if missing_values > 0:
            logger.warning(
                f"Dataset contains "
                f"{missing_values} missing values."
            )

        duplicate_numbers = (
            df["phoneNumber"]
            .duplicated()
            .sum()
        )

        if duplicate_numbers > 0:
            logger.warning(
                f"{duplicate_numbers} duplicate "
                f"phone numbers detected."
            )

        logger.info(
            "Dataset validation completed."
        )

        return True

    # ==================================================
    # SAVE DATASET
    # ==================================================

    def save_dataset(
        self,
        df: pd.DataFrame,
        output_path=GENERATED_DATASET_PATH
    ) -> None:
        """
        Save dataset as CSV.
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
    # DATASET REPORT
    # ==================================================

    def generate_report(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Generate dataset statistics report.
        """

        fraud_ratio = (
            self.calculate_fraud_ratio(df)
        )

        print("\n" + "=" * 60)
        print("TELESENTRY AI DATA REPORT")
        print("=" * 60)

        print(
            f"Total Records: {len(df):,}"
        )

        print(
            f"Total Features: {df.shape[1]}"
        )

        print(
            f"Fraud Percentage: "
            f"{fraud_ratio:.2f}%"
        )

        print(
            f"Legitimate Percentage: "
            f"{100 - fraud_ratio:.2f}%"
        )

        print("\nUser Profile Counts:")

        print(
            df["userType"]
            .value_counts()
        )

        print("=" * 60)

# ==================================================
# MAIN FUNCTION
# ==================================================

def main():
    """
    Main execution function.
    """

    logger.info(
        "Starting TeleSentry AI Dataset Pipeline"
    )

    generator = (
        TelecomDatasetGenerator()
    )

    dataset = (
        generator.generate_dataset()
    )

    generator.validate_dataset(
        dataset
    )

    generator.dataset_summary(
        dataset
    )

    generator.generate_report(
        dataset
    )

    generator.save_dataset(
        dataset
    )

    print("\n")
    print("=" * 60)
    print("DATASET GENERATION COMPLETED")
    print("=" * 60)
    print(
        f"Dataset saved to:\n"
        f"{GENERATED_DATASET_PATH}"
    )
    print("=" * 60)

    logger.info(
        "Dataset generation completed."
    )


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
