"""
====================================================
TeleSentry AI
Global Project Constants
====================================================

This module contains all reusable constants used
throughout the project.

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

from pathlib import Path

# ====================================================
# PROJECT INFORMATION
# ====================================================

PROJECT_NAME = "TeleSentry AI"

PROJECT_VERSION = "1.0.0"

PROJECT_DESCRIPTION = (
    "Real-Time Telecom Fraud Detection & "
    "Risk Intelligence Platform"
)

AUTHOR = "Satvik Jambagi"

RANDOM_STATE = 42

# ====================================================
# ROOT DIRECTORY
# ====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

# ====================================================
# DATA DIRECTORIES
# ====================================================

DATA_DIR = ROOT_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

# ====================================================
# MODEL DIRECTORIES
# ====================================================

MODEL_DIR = ROOT_DIR / "saved_models"

REPORT_DIR = ROOT_DIR / "reports"

# ====================================================
# DATASET FILES
# ====================================================

GENERATED_DATASET_PATH = (
    SYNTHETIC_DATA_DIR / "generated_dataset.csv"
)

TRAIN_DATA_PATH = (
    PROCESSED_DATA_DIR / "train.csv"
)

TEST_DATA_PATH = (
    PROCESSED_DATA_DIR / "test.csv"
)

VALIDATION_DATA_PATH = (
    PROCESSED_DATA_DIR / "validation.csv"
)
TRAIN_RULE_DATA_PATH = (
    PROCESSED_DATA_DIR /
    "train_rule_features.csv"
)

VALIDATION_RULE_DATA_PATH = (
    PROCESSED_DATA_DIR /
    "validation_rule_features.csv"
)

TEST_RULE_DATA_PATH = (
    PROCESSED_DATA_DIR /
    "test_rule_features.csv"
)

# ====================================================
# MODEL FILES
# ====================================================

ISOLATION_FOREST_MODEL = (
    MODEL_DIR / "isolation_forest.pkl"
)

RANDOM_FOREST_MODEL = (
    MODEL_DIR / "random_forest.pkl"
)

SCALER_PATH = (
    MODEL_DIR / "scaler.pkl"
)

LABEL_ENCODER_PATH = (
    MODEL_DIR / "label_encoder.pkl"
)

# ====================================================
# FRAUD LABELS
# ====================================================

LEGITIMATE_LABEL = "LEGITIMATE"

FRAUD_LABEL = "FRAUD"

LABEL_MAPPING = {
    LEGITIMATE_LABEL: 0,
    FRAUD_LABEL: 1
}

# ====================================================
# USER PROFILES
# ====================================================

DELIVERY_PARTNER = "DELIVERY_PARTNER"

REGULAR_USER = "REGULAR_USER"

BUSINESS_USER = "BUSINESS_USER"

TRAVELING_PROFESSIONAL = "TRAVELING_PROFESSIONAL"

DIGITAL_ARREST_BOT = "DIGITAL_ARREST_BOT"

TRADITIONAL_SCAMMER = "TRADITIONAL_SCAMMER"

LOW_VOLUME_SCAMMER = "LOW_VOLUME_SCAMMER"

USER_PROFILES = [
    DELIVERY_PARTNER,
    REGULAR_USER,
    BUSINESS_USER,
    TRAVELING_PROFESSIONAL,
    DIGITAL_ARREST_BOT,
    TRADITIONAL_SCAMMER,
    LOW_VOLUME_SCAMMER
]

# ====================================================
# RAW FEATURES
# ====================================================

BASE_FEATURES = [
    "avgDuration",
    "callFrequency",
    "uniqueContacts",
    "avgCallDistance",
    "circleDiversity"
]

# ====================================================
# ENGINEERED FEATURES
# ====================================================

ENGINEERED_FEATURES = [
    "call_intensity",
    "distance_per_call",
    "contact_circle_ratio",
    "high_freq_long_distance",
    "delivery_pattern"
]

# ====================================================
# FINAL MODEL FEATURES
# ====================================================

RULE_FEATURES = [
    "delivery_partner",
    "business_user",
    "traveler",
    "digital_arrest",
    "mass_calling",
    "long_distance_scam"
]

MODEL_FEATURES = (
    BASE_FEATURES +
    ENGINEERED_FEATURES +
    RULE_FEATURES
)

# ====================================================
# TRAIN TEST SPLIT
# ====================================================

TRAIN_SPLIT = 0.70

TEST_SPLIT = 0.20

VALIDATION_SPLIT = 0.10

# ====================================================
# SYNTHETIC DATA GENERATION
# ====================================================

DEFAULT_DELIVERY_SAMPLES = 2000

DEFAULT_REGULAR_SAMPLES = 4000

DEFAULT_BUSINESS_SAMPLES = 1500

DEFAULT_TRAVELING_SAMPLES = 1000

DEFAULT_DIGITAL_ARREST_SAMPLES = 2000

DEFAULT_TRADITIONAL_SCAMMER_SAMPLES = 1500

DEFAULT_LOW_VOLUME_SCAMMER_SAMPLES = 1000

# ====================================================
# ISOLATION FOREST CONFIGURATION
# ====================================================

IF_N_ESTIMATORS = 200

IF_CONTAMINATION = 0.18

IF_MAX_SAMPLES = 256

# ====================================================
# RANDOM FOREST CONFIGURATION
# ====================================================

RF_N_ESTIMATORS = 300

RF_MAX_DEPTH = 12

RF_MIN_SAMPLES_SPLIT = 10

# ====================================================
# FRAUD THRESHOLDS
# ====================================================

DELIVERY_CALL_THRESHOLD = 50

DELIVERY_DISTANCE_THRESHOLD = 10

HIGH_DISTANCE_THRESHOLD = 1000

HIGH_FREQUENCY_THRESHOLD = 40

HIGH_CALL_INTENSITY_THRESHOLD = 5

# ====================================================
# REPORT FILES
# ====================================================

CONFUSION_MATRIX_REPORT = (
    REPORT_DIR / "confusion_matrix.png"
)

ROC_CURVE_REPORT = (
    REPORT_DIR / "roc_curve.png"
)

FEATURE_IMPORTANCE_REPORT = (
    REPORT_DIR / "feature_importance.png"
)

CLASSIFICATION_REPORT_FILE = (
    REPORT_DIR / "classification_report.txt"
)

EVALUATION_JSON_FILE = (
    REPORT_DIR / "evaluation_report.json"
)

# ====================================================
# CREATE REQUIRED DIRECTORIES
# ====================================================

REQUIRED_DIRECTORIES = [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR
]
