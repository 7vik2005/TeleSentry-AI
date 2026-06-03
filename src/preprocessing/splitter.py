"""
====================================================
TeleSentry AI
Dataset Splitting Pipeline
====================================================

Creates:

1. Training Dataset
2. Validation Dataset
3. Testing Dataset

Uses stratified sampling to preserve
fraud distribution.

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import pandas as pd

from sklearn.model_selection import (
    train_test_split
)

from src.utils.logger import get_logger

from src.utils.constants import (
    PROCESSED_DATA_DIR,
    TRAIN_SPLIT,
    TEST_SPLIT,
    VALIDATION_SPLIT,
    RANDOM_STATE,
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VALIDATION_DATA_PATH
)

logger = get_logger(__name__)


class DatasetSplitter:
    """
    Dataset Splitting Pipeline
    """

    def __init__(
        self,
        input_path=(
            PROCESSED_DATA_DIR /
            "cleaned_dataset.csv"
        )
    ):
        self.input_path = input_path

        logger.info(
            "DatasetSplitter initialized."
        )

    # ==================================================
    # LOAD DATASET
    # ==================================================

    def load_dataset(
        self
    ) -> pd.DataFrame:
        """
        Load cleaned dataset.
        """

        logger.info(
            f"Loading dataset from "
            f"{self.input_path}"
        )

        df = pd.read_csv(
            self.input_path
        )

        logger.info(
            f"Dataset loaded: "
            f"{df.shape}"
        )

        return df

    # ==================================================
    # DATA DISTRIBUTION REPORT
    # ==================================================

    def show_distribution(
        self,
        df: pd.DataFrame,
        dataset_name: str
    ) -> None:
        """
        Display fraud distribution.
        """

        print("\n" + "=" * 60)

        print(
            f"{dataset_name.upper()} DATASET"
        )

        print("=" * 60)

        print(
            f"Rows: {len(df):,}"
        )

        print("\nLabel Distribution:")

        print(
            df["label"]
            .value_counts()
        )

        fraud_percentage = (
            (
                df["label"] == "FRAUD"
            ).sum()
            / len(df)
        ) * 100

        print(
            f"\nFraud Percentage: "
            f"{fraud_percentage:.2f}%"
        )

        print("=" * 60)

    # ==================================================
    # FIRST SPLIT
    # ==================================================

    def split_train_temp(
        self,
        df: pd.DataFrame
    ):
        """
        Split into:

        Train = 70%
        Temp = 30%

        Temp later becomes:
        Validation + Test
        """

        logger.info(
            "Creating training split..."
        )

        train_df, temp_df = train_test_split(
            df,
            test_size=(
                TEST_SPLIT +
                VALIDATION_SPLIT
            ),
            random_state=RANDOM_STATE,
            stratify=df["label"]
        )

        logger.info(
            "Training split completed."
        )

        return train_df, temp_df
    # ==================================================
    # SECOND SPLIT
    # ==================================================

    def split_validation_test(
        self,
        temp_df: pd.DataFrame
    ):
        """
        Split temporary dataset into:

        Validation = 10%
        Test = 20%

        Since temp_df is 30% of original data:
        Validation = 1/3 of temp
        Test = 2/3 of temp
        """

        logger.info(
            "Creating validation and test splits..."
        )

        validation_ratio = (
            VALIDATION_SPLIT /
            (VALIDATION_SPLIT + TEST_SPLIT)
        )

        validation_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - validation_ratio),
            random_state=RANDOM_STATE,
            stratify=temp_df["label"]
        )

        logger.info(
            "Validation/Test split completed."
        )

        return validation_df, test_df

    # ==================================================
    # SAVE DATASETS
    # ==================================================

    def save_datasets(
        self,
        train_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> None:
        """
        Save train, validation and test datasets.
        """

        logger.info(
            "Saving split datasets..."
        )

        train_df.to_csv(
            TRAIN_DATA_PATH,
            index=False
        )

        validation_df.to_csv(
            VALIDATION_DATA_PATH,
            index=False
        )

        test_df.to_csv(
            TEST_DATA_PATH,
            index=False
        )

        logger.info(
            "All datasets saved successfully."
        )

    # ==================================================
    # SPLIT SUMMARY
    # ==================================================

    def split_summary(
        self,
        train_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> None:
        """
        Display split statistics.
        """

        print("\n")
        print("=" * 70)
        print("TELESENTRY AI DATASET SPLIT SUMMARY")
        print("=" * 70)

        print(
            f"\nTraining Rows: "
            f"{len(train_df):,}"
        )

        print(
            f"Validation Rows: "
            f"{len(validation_df):,}"
        )

        print(
            f"Testing Rows: "
            f"{len(test_df):,}"
        )

        total = (
            len(train_df)
            + len(validation_df)
            + len(test_df)
        )

        print(
            f"\nTotal Rows: "
            f"{total:,}"
        )

        print("=" * 70)

    # ==================================================
    # COMPLETE SPLITTING PIPELINE
    # ==================================================

    def run_pipeline(
        self
    ):
        """
        Execute complete splitting pipeline.
        """

        logger.info(
            "Starting dataset splitting pipeline..."
        )

        df = self.load_dataset()

        train_df, temp_df = (
            self.split_train_temp(df)
        )

        validation_df, test_df = (
            self.split_validation_test(
                temp_df
            )
        )

        self.show_distribution(
            train_df,
            "Train"
        )

        self.show_distribution(
            validation_df,
            "Validation"
        )

        self.show_distribution(
            test_df,
            "Test"
        )

        self.split_summary(
            train_df,
            validation_df,
            test_df
        )

        self.save_datasets(
            train_df,
            validation_df,
            test_df
        )

        logger.info(
            "Dataset splitting completed."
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

    splitter = DatasetSplitter()

    splitter.run_pipeline()


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
