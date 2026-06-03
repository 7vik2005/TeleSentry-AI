"""
====================================================
TeleSentry AI
Hybrid Rule Engine
====================================================

Pre-ML fraud intelligence layer.

Provides:

1. Delivery Partner Protection
2. Business User Protection
3. Traveler Protection
4. Fraud Detection Rules
5. Risk Scoring

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import pandas as pd

from src.utils.logger import get_logger

from src.utils.constants import (
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    TEST_DATA_PATH,
    DELIVERY_CALL_THRESHOLD,
    DELIVERY_DISTANCE_THRESHOLD,
    HIGH_DISTANCE_THRESHOLD,
    HIGH_FREQUENCY_THRESHOLD
)

logger = get_logger(__name__)


class FraudRuleEngine:
    """
    Hybrid Rule Engine
    """

    def __init__(self):

        logger.info(
            "FraudRuleEngine initialized."
        )

    # ==================================================
    # RULE 1
    # DELIVERY PARTNER PROTECTION
    # ==================================================

    def delivery_partner_rule(
        self,
        row
    ) -> bool:
        """
        Protect delivery personnel
        from false positives.

        Pattern:
        High calls
        Low distance
        Single circle
        """

        return (
            row["callFrequency"]
            >= DELIVERY_CALL_THRESHOLD
            and
            row["avgCallDistance"]
            <= DELIVERY_DISTANCE_THRESHOLD
            and
            row["circleDiversity"] == 1
        )

    # ==================================================
    # RULE 2
    # BUSINESS USER PROTECTION
    # ==================================================

    def business_user_rule(
        self,
        row
    ) -> bool:
        """
        Business calling pattern.
        """

        return (
            row["callFrequency"] >= 20
            and
            row["callFrequency"] <= 60
            and
            row["avgDuration"] >= 15
            and
            row["uniqueContacts"] >= 20
        )

    # ==================================================
    # RULE 3
    # TRAVELER PROTECTION
    # ==================================================

    def traveler_rule(
        self,
        row
    ) -> bool:
        """
        Frequent travel behavior.

        High distance
        Multiple circles
        Not necessarily fraud.
        """

        return (
            row["avgCallDistance"] > 500
            and
            row["circleDiversity"] >= 3
            and
            row["avgDuration"] > 30
        )
    # ==================================================
    # RULE 4
    # DIGITAL ARREST DETECTION
    # ==================================================

    def digital_arrest_rule(
        self,
        row
    ) -> bool:
        """
        Detect digital arrest scam patterns.

        Characteristics:
        ----------------
        Extremely high frequency
        Very short calls
        Huge geographic spread
        """

        return (
            row["callFrequency"] >= 50
            and
            row["avgDuration"] <= 15
            and
            row["avgCallDistance"] >= 1000
            and
            row["circleDiversity"] >= 4
        )

    # ==================================================
    # RULE 5
    # MASS CALLING DETECTION
    # ==================================================

    def mass_calling_rule(
        self,
        row
    ) -> bool:
        """
        Detect mass-calling campaigns.

        Typical robocall behavior.
        """

        return (
            row["callFrequency"] >= 70
            and
            row["uniqueContacts"] >= 50
        )

    # ==================================================
    # RULE 6
    # LONG DISTANCE SCAM
    # ==================================================

    def long_distance_scam_rule(
        self,
        row
    ) -> bool:
        """
        Detect geographically distributed scams.
        """

        return (
            row["avgCallDistance"]
            >= HIGH_DISTANCE_THRESHOLD
            and
            row["callFrequency"]
            >= HIGH_FREQUENCY_THRESHOLD
        )

    # ==================================================
    # RISK SCORE
    # ==================================================

    def calculate_risk_score(
        self,
        row
    ) -> int:
        """
        Rule-based risk score.

        Range:
        ------
        0 - 100
        """

        score = 0

        # Fraud indicators

        if self.digital_arrest_rule(row):
            score += 40

        if self.mass_calling_rule(row):
            score += 20

        if self.long_distance_scam_rule(row):
            score += 20

        # Additional telecom behavior scoring

        if row["callFrequency"] > 80:
            score += 10

        if row["avgCallDistance"] > 1500:
            score += 10

        if row["circleDiversity"] > 4:
            score += 5

        # Legitimate protections

        if self.delivery_partner_rule(row):
            score -= 40

        if self.business_user_rule(row):
            score -= 20

        if self.traveler_rule(row):
            score -= 15

        score = max(score, 0)

        score = min(score, 100)

        return score

    # ==================================================
    # RISK CATEGORY
    # ==================================================

    def risk_category(
        self,
        risk_score: int
    ) -> str:
        """
        Convert risk score
        into category.
        """

        if risk_score >= 75:
            return "CRITICAL"

        elif risk_score >= 50:
            return "HIGH"

        elif risk_score >= 25:
            return "MEDIUM"

        return "LOW"
    # ==================================================
    # RULE-BASED ANALYSIS
    # ==================================================

    def analyze_record(
        self,
        row
    ) -> dict:
        """
        Analyze a single telecom record.

        Returns:
        --------
        Rule decisions
        Risk score
        Risk category
        """

        risk_score = self.calculate_risk_score(
            row
        )

        return {
            "delivery_partner":
                self.delivery_partner_rule(row),

            "business_user":
                self.business_user_rule(row),

            "traveler":
                self.traveler_rule(row),

            "digital_arrest":
                self.digital_arrest_rule(row),

            "mass_calling":
                self.mass_calling_rule(row),

            "long_distance_scam":
                self.long_distance_scam_rule(row),

            "risk_score":
                risk_score,

            "risk_category":
                self.risk_category(
                    risk_score
                )
        }

    # ==================================================
    # APPLY RULES TO DATAFRAME
    # ==================================================

    def apply_rules(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply rule engine to dataset.
        """

        logger.info(
            "Applying rule engine..."
        )

        rule_results = []

        for _, row in df.iterrows():

            result = self.analyze_record(
                row
            )

            rule_results.append(result)

        rule_df = pd.DataFrame(
            rule_results
        )

        # Remove old rule columns if they exist

        rule_columns = [
            "delivery_partner",
            "business_user",
            "traveler",
            "digital_arrest",
            "mass_calling",
            "long_distance_scam",
            "risk_score",
            "risk_category"
        ]

        df = df.drop(
            columns=[
                col for col in rule_columns
                if col in df.columns
            ],
            errors="ignore"
        )

        final_df = pd.concat(
            [
                df.reset_index(drop=True),
                rule_df.reset_index(drop=True)
            ],
            axis=1
        )

        logger.info(
            "Rule engine completed."
        )

        return final_df

    # ==================================================
    # RULE SUMMARY
    # ==================================================

    def rule_summary(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Display rule analytics.
        """

        print("\n")
        print("=" * 70)
        print("RULE ENGINE SUMMARY")
        print("=" * 70)

        print(
            "\nDelivery Partner Matches:"
        )

        print(
            df["delivery_partner"]
            .sum()
        )

        print(
            "\nBusiness User Matches:"
        )

        print(
            df["business_user"]
            .sum()
        )

        print(
            "\nTraveler Matches:"
        )

        print(
            df["traveler"]
            .sum()
        )

        print(
            "\nDigital Arrest Matches:"
        )

        print(
            df["digital_arrest"]
            .sum()
        )

        print(
            "\nMass Calling Matches:"
        )

        print(
            df["mass_calling"]
            .sum()
        )

        print(
            "\nLong Distance Scam Matches:"
        )

        print(
            df["long_distance_scam"]
            .sum()
        )

        print("\nRisk Category Distribution:")

        print(
            df["risk_category"]
            .value_counts()
        )

        print("=" * 70)

    # ==================================================
    # RULE PIPELINE
    # ==================================================

    def run_pipeline(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Execute complete rule pipeline.
        """

        df = self.apply_rules(df)

        self.rule_summary(df)

        return df
    def save_dataset(
        self,
        df,
        output_path
    ):
        """
        Save rule-enhanced dataset.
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
    def process_and_save_dataset(
        self,
        input_path,
        output_path,
        dataset_name
    ):
        logger.info(
            f"Processing {dataset_name}..."
        )

        df = pd.read_csv(
            input_path
        )

        df = self.apply_rules(df)

        self.save_dataset(
            df,
            output_path
        )

        return df
# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    logger.info(
        "Starting Rule Engine..."
    )

    engine = FraudRuleEngine()

    train_df = (
        engine.process_and_save_dataset(
            TRAIN_DATA_PATH,
            TRAIN_DATA_PATH,
            "TRAIN"
        )
    )

    validation_df = (
        engine.process_and_save_dataset(
            VALIDATION_DATA_PATH,
            VALIDATION_DATA_PATH,
            "VALIDATION"
        )
    )

    test_df = (
        engine.process_and_save_dataset(
            TEST_DATA_PATH,
            TEST_DATA_PATH,
            "TEST"
        )
    )

    engine.rule_summary(
        train_df
    )

    logger.info(
        "Rule Engine completed."
    )


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
