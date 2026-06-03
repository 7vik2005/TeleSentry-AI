"""
====================================================
TeleSentry AI
Dataset Cleaning & Validation Pipeline
====================================================

Performs:

1. Data Loading
2. Missing Value Analysis
3. Duplicate Detection
4. Data Type Validation
5. Dataset Quality Reporting

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import pandas as pd
import numpy as np

from pathlib import Path

from src.utils.logger import get_logger

from src.utils.constants import (
    GENERATED_DATASET_PATH,
    PROCESSED_DATA_DIR
)

logger = get_logger(__name__)


class DatasetCleaner:
    """
    Dataset Cleaning Pipeline
    """

    def __init__(
        self,
        input_path=GENERATED_DATASET_PATH
    ):
        self.input_path = input_path

        logger.info(
            "DatasetCleaner initialized."
        )

    # ==================================================
    # LOAD DATASET
    # ==================================================

    def load_dataset(self) -> pd.DataFrame:
        """
        Load dataset from disk.
        """

        logger.info(
            f"Loading dataset from {self.input_path}"
        )

        df = pd.read_csv(
            self.input_path
        )

        logger.info(
            f"Dataset loaded successfully: "
            f"{df.shape}"
        )

        return df

    # ==================================================
    # MISSING VALUE REPORT
    # ==================================================

    def check_missing_values(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze missing values.
        """

        logger.info(
            "Checking missing values..."
        )

        missing_report = pd.DataFrame({
            "Column":
                df.columns,

            "Missing_Count":
                df.isnull().sum().values,

            "Missing_Percentage":
                (
                    df.isnull().sum()
                    / len(df)
                ) * 100
        })

        missing_report = (
            missing_report
            .sort_values(
                by="Missing_Count",
                ascending=False
            )
        )

        return missing_report

    # ==================================================
    # DUPLICATE CHECK
    # ==================================================

    def check_duplicates(
        self,
        df: pd.DataFrame
    ) -> int:
        """
        Count duplicate rows.
        """

        duplicate_count = (
            df.duplicated()
            .sum()
        )

        logger.info(
            f"Duplicate rows found: "
            f"{duplicate_count}"
        )

        return duplicate_count

    # ==================================================
    # REMOVE DUPLICATES
    # ==================================================

    def remove_duplicates(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Remove duplicate records.
        """

        initial_rows = len(df)

        df = df.drop_duplicates()

        removed_rows = (
            initial_rows - len(df)
        )

        logger.info(
            f"Removed {removed_rows} "
            f"duplicate rows."
        )

        return df

    # ==================================================
    # DATA TYPE REPORT
    # ==================================================

    def datatype_report(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate datatype report.
        """

        report = pd.DataFrame({
            "Column":
                df.columns,

            "DataType":
                df.dtypes.values
        })

        return report

    # ==================================================
    # BASIC QUALITY REPORT
    # ==================================================

    def generate_quality_report(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Print dataset quality report.
        """

        logger.info(
            "Generating quality report..."
        )

        print("\n" + "=" * 60)
        print("DATA QUALITY REPORT")
        print("=" * 60)

        print(
            f"Rows: {len(df):,}"
        )

        print(
            f"Columns: {df.shape[1]}"
        )

        print(
            f"Duplicate Rows: "
            f"{self.check_duplicates(df)}"
        )

        print(
            f"Missing Values: "
            f"{df.isnull().sum().sum()}"
        )

        print("=" * 60)
    # ==================================================
    # NUMERIC RANGE VALIDATION
    # ==================================================

    def validate_numeric_ranges(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Validate numerical feature ranges.
        """

        logger.info(
            "Validating numeric feature ranges..."
        )

        numeric_columns = [
            "callFrequency",
            "avgDuration",
            "uniqueContacts",
            "avgCallDistance",
            "circleDiversity"
        ]

        for column in numeric_columns:

            minimum = df[column].min()
            maximum = df[column].max()

            logger.info(
                f"{column}: "
                f"Min={minimum}, "
                f"Max={maximum}"
            )

    # ==================================================
    # COLUMN VALIDATION
    # ==================================================

    def validate_required_columns(
        self,
        df: pd.DataFrame
    ) -> bool:
        """
        Ensure all required columns exist.
        """

        required_columns = [
            "phoneNumber",
            "callFrequency",
            "avgDuration",
            "uniqueContacts",
            "avgCallDistance",
            "circleDiversity",
            "label",
            "userType"
        ]

        missing_columns = []

        for column in required_columns:

            if column not in df.columns:
                missing_columns.append(column)

        if missing_columns:

            logger.error(
                f"Missing Columns: "
                f"{missing_columns}"
            )

            return False

        logger.info(
            "Required column validation passed."
        )

        return True

    # ==================================================
    # SAVE CLEAN DATASET
    # ==================================================

    def save_clean_dataset(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Save cleaned dataset.
        """

        output_path = (
            PROCESSED_DATA_DIR /
            "cleaned_dataset.csv"
        )

        logger.info(
            f"Saving cleaned dataset to "
            f"{output_path}"
        )

        df.to_csv(
            output_path,
            index=False
        )

        logger.info(
            "Cleaned dataset saved."
        )

    # ==================================================
    # COMPLETE CLEANING PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ) -> pd.DataFrame:
        """
        Execute complete cleaning pipeline.
        """

        logger.info(
            "Starting cleaning pipeline..."
        )

        # Load dataset
        df = self.load_dataset()

        # Missing values
        missing_report = (
            self.check_missing_values(df)
        )

        print("\nMissing Value Report:")
        print(missing_report.head(20))

        logger.info(
            "Missing value analysis completed."
        )

        # Duplicates
        df = self.remove_duplicates(df)

        # Column validation
        self.validate_required_columns(df)

        # Numeric validation
        self.validate_numeric_ranges(df)

        # Quality report
        self.generate_quality_report(df)

        # Save cleaned dataset
        self.save_clean_dataset(df)

        logger.info(
            "Cleaning pipeline completed."
        )

        return df
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    cleaner = DatasetCleaner()

    cleaner.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
