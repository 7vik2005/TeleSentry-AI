"""
====================================================
TeleSentry AI
Telecom User Profile Generator
====================================================

Generates realistic telecom user profiles for:

LEGITIMATE USERS
----------------
1. Delivery Partners
2. Regular Users
3. Business Users
4. Traveling Professionals

FRAUD USERS
-----------
5. Digital Arrest Bots
6. Traditional Scammers
7. Low Volume Scammers

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import random
import numpy as np
import pandas as pd

from src.utils.constants import (
    LEGITIMATE_LABEL,
    FRAUD_LABEL,
    DELIVERY_PARTNER,
    REGULAR_USER,
    BUSINESS_USER,
    TRAVELING_PROFESSIONAL,
    DIGITAL_ARREST_BOT,
    TRADITIONAL_SCAMMER,
    LOW_VOLUME_SCAMMER,
    RANDOM_STATE
)

from src.utils.logger import get_logger


logger = get_logger(__name__)


class TelecomProfileGenerator:
    """
    Generates realistic telecom user behaviour
    patterns for fraud detection model training.
    """

    def __init__(
        self,
        random_seed: int = RANDOM_STATE
    ):
        """
        Initialize random seeds for reproducibility.
        """

        self.random_seed = random_seed

        np.random.seed(random_seed)

        random.seed(random_seed)

        logger.info(
            "TelecomProfileGenerator initialized."
        )

    # ====================================================
    # DELIVERY PARTNER
    # ====================================================

    def generate_delivery_partners(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Delivery Partner Profiles

        Characteristics:
        ----------------
        High Call Frequency
        Low Call Distance
        Single Circle

        These users are protected
        by the Rule Engine.
        """

        logger.info(
            f"Generating {n_samples} delivery partners..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    40,
                    81,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    3,
                    15,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    30,
                    101,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    0.5,
                    9.5,
                    n_samples
                ),

            "circleDiversity":
                np.ones(
                    n_samples,
                    dtype=int
                ),

            "label":
                [LEGITIMATE_LABEL] * n_samples,

            "userType":
                [DELIVERY_PARTNER] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # REGULAR USER
    # ====================================================

    def generate_regular_users(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Regular Users

        Characteristics:
        ----------------
        Low Frequency
        Longer Calls
        Moderate Contacts
        Small Circle Diversity
        """

        logger.info(
            f"Generating {n_samples} regular users..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    5,
                    26,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    30,
                    300,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    10,
                    51,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    5,
                    500,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    1,
                    4,
                    n_samples
                ),

            "label":
                [LEGITIMATE_LABEL] * n_samples,

            "userType":
                [REGULAR_USER] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # BUSINESS USER
    # ====================================================

    def generate_business_users(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Business Users

        Characteristics:
        ----------------
        Medium Frequency
        Medium Duration
        Professional Calling Pattern
        """

        logger.info(
            f"Generating {n_samples} business users..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    20,
                    51,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    15,
                    120,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    25,
                    76,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    10,
                    800,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    1,
                    4,
                    n_samples
                ),

            "label":
                [LEGITIMATE_LABEL] * n_samples,

            "userType":
                [BUSINESS_USER] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # TRAVELING PROFESSIONAL
    # ====================================================

    def generate_traveling_professionals(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Traveling Professionals

        Characteristics:
        ----------------
        Frequent inter-city communication
        Higher call distance
        Multiple telecom circles

        Legitimate behavior that can
        sometimes look suspicious.
        """

        logger.info(
            f"Generating {n_samples} traveling professionals..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    15,
                    41,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    60,
                    250,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    20,
                    61,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    100,
                    1500,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    2,
                    5,
                    n_samples
                ),

            "label":
                [LEGITIMATE_LABEL] * n_samples,

            "userType":
                [TRAVELING_PROFESSIONAL] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # DIGITAL ARREST BOT
    # ====================================================

    def generate_digital_arrest_bots(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Digital Arrest Scam Bots

        Characteristics:
        ----------------
        Very high call volume
        Extremely short calls
        Huge geographic spread
        Multiple circles

        High-risk fraud pattern.
        """

        logger.info(
            f"Generating {n_samples} digital arrest bots..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    45,
                    101,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    2,
                    10,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    50,
                    201,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    1000,
                    3000,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    4,
                    9,
                    n_samples
                ),

            "label":
                [FRAUD_LABEL] * n_samples,

            "userType":
                [DIGITAL_ARREST_BOT] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # TRADITIONAL SCAMMER
    # ====================================================

    def generate_traditional_scammers(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Traditional Phone Scammers

        Characteristics:
        ----------------
        Medium to high frequency
        Medium call duration
        Long-distance operations

        Fraud profile.
        """

        logger.info(
            f"Generating {n_samples} traditional scammers..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    30,
                    61,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    10,
                    60,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    20,
                    81,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    500,
                    2000,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    2,
                    6,
                    n_samples
                ),

            "label":
                [FRAUD_LABEL] * n_samples,

            "userType":
                [TRADITIONAL_SCAMMER] * n_samples
        }

        return pd.DataFrame(data)

    # ====================================================
    # LOW VOLUME SCAMMER
    # ====================================================

    def generate_low_volume_scammers(
        self,
        n_samples: int
    ) -> pd.DataFrame:
        """
        Generate Low Volume Scammers

        Characteristics:
        ----------------
        Fewer calls
        Targeted attacks
        Long-distance operations

        Hardest fraud type to detect.
        """

        logger.info(
            f"Generating {n_samples} low-volume scammers..."
        )

        data = {
            "callFrequency":
                np.random.randint(
                    20,
                    46,
                    n_samples
                ),

            "avgDuration":
                np.random.uniform(
                    15,
                    90,
                    n_samples
                ),

            "uniqueContacts":
                np.random.randint(
                    15,
                    51,
                    n_samples
                ),

            "avgCallDistance":
                np.random.uniform(
                    800,
                    2500,
                    n_samples
                ),

            "circleDiversity":
                np.random.randint(
                    3,
                    7,
                    n_samples
                ),

            "label":
                [FRAUD_LABEL] * n_samples,

            "userType":
                [LOW_VOLUME_SCAMMER] * n_samples
        }

        return pd.DataFrame(data)
    # ====================================================
    # PHONE NUMBER GENERATION
    # ====================================================

    def generate_phone_numbers(
        self,
        n_samples: int
    ) -> list:
        """
        Generate realistic Indian mobile numbers.
        """

        phone_numbers = []

        for _ in range(n_samples):

            first_digit = random.choice(
                ["6", "7", "8", "9"]
            )

            remaining_digits = "".join(
                random.choices(
                    "0123456789",
                    k=9
                )
            )

            phone_numbers.append(
                f"+91{first_digit}{remaining_digits}"
            )

        return phone_numbers

    # ====================================================
    # IMEI GENERATION
    # ====================================================

    def generate_imei_numbers(
        self,
        n_samples: int
    ) -> list:
        """
        Generate synthetic IMEI numbers.
        """

        imei_numbers = []

        for _ in range(n_samples):

            imei = "".join(
                random.choices(
                    "0123456789",
                    k=15
                )
            )

            imei_numbers.append(imei)

        return imei_numbers

    # ====================================================
    # MOBILE OPERATORS
    # ====================================================

    def generate_operators(
        self,
        n_samples: int
    ) -> list:
        """
        Generate telecom operator distribution.
        """

        operators = [
            "JIO",
            "AIRTEL",
            "VODAFONE_IDEA",
            "BSNL"
        ]

        probabilities = [
            0.45,
            0.30,
            0.20,
            0.05
        ]

        return list(
            np.random.choice(
                operators,
                size=n_samples,
                p=probabilities
            )
        )

    # ====================================================
    # DEVICE TYPES
    # ====================================================

    def generate_device_types(
        self,
        n_samples: int
    ) -> list:
        """
        Generate smartphone categories.
        """

        device_types = [
            "ANDROID",
            "IPHONE",
            "FEATURE_PHONE"
        ]

        probabilities = [
            0.75,
            0.20,
            0.05
        ]

        return list(
            np.random.choice(
                device_types,
                size=n_samples,
                p=probabilities
            )
        )

    # ====================================================
    # STATES
    # ====================================================

    def generate_states(
        self,
        n_samples: int
    ) -> list:
        """
        Generate Indian state distribution.
        """

        states = [
            "Maharashtra",
            "Karnataka",
            "Delhi",
            "Tamil Nadu",
            "Gujarat",
            "Uttar Pradesh",
            "West Bengal",
            "Telangana"
        ]

        return list(
            np.random.choice(
                states,
                size=n_samples
            )
        )

    # ====================================================
    # AGE GROUPS
    # ====================================================

    def generate_age_groups(
        self,
        n_samples: int
    ) -> list:
        """
        Generate user age categories.
        """

        age_groups = [
            "18-25",
            "26-35",
            "36-45",
            "46-60",
            "60+"
        ]

        probabilities = [
            0.25,
            0.35,
            0.20,
            0.15,
            0.05
        ]

        return list(
            np.random.choice(
                age_groups,
                size=n_samples,
                p=probabilities
            )
        )

    # ====================================================
    # GENDER
    # ====================================================

    def generate_gender(
        self,
        n_samples: int
    ) -> list:
        """
        Generate gender values.
        """

        genders = [
            "MALE",
            "FEMALE"
        ]

        return list(
            np.random.choice(
                genders,
                size=n_samples
            )
        )

    # ====================================================
    # ENRICH DATASET
    # ====================================================

    def enrich_dataset(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Add telecom metadata columns.

        Makes the dataset more realistic.
        """

        logger.info(
            "Adding telecom metadata..."
        )

        n_samples = len(df)

        df.insert(
            0,
            "phoneNumber",
            self.generate_phone_numbers(
                n_samples
            )
        )

        df["imeiNumber"] = (
            self.generate_imei_numbers(
                n_samples
            )
        )

        df["operator"] = (
            self.generate_operators(
                n_samples
            )
        )

        df["deviceType"] = (
            self.generate_device_types(
                n_samples
            )
        )

        df["state"] = (
            self.generate_states(
                n_samples
            )
        )

        df["ageGroup"] = (
            self.generate_age_groups(
                n_samples
            )
        )

        df["gender"] = (
            self.generate_gender(
                n_samples
            )
        )

        return df
