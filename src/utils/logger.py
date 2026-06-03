"""
====================================================
TeleSentry AI
Centralized Logging System
====================================================

Provides:

1. Console Logging
2. File Logging
3. Standard Formatting
4. Module-Level Loggers

Author : Satvik Jambagi
Project: TeleSentry AI
====================================================
"""

import logging
from pathlib import Path
from datetime import datetime

from src.utils.constants import ROOT_DIR


# ====================================================
# LOG DIRECTORY
# ====================================================

LOG_DIR = ROOT_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)

# ====================================================
# LOG FILE NAME
# ====================================================

CURRENT_DATE = datetime.now().strftime("%Y-%m-%d")

LOG_FILE = LOG_DIR / f"telesentry_{CURRENT_DATE}.log"


# ====================================================
# LOG FORMAT
# ====================================================

LOG_FORMAT = (
    "%(asctime)s | "
    "%(levelname)-8s | "
    "%(name)s | "
    "%(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ====================================================
# ROOT LOGGER CONFIGURATION
# ====================================================

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)


# ====================================================
# LOGGER FACTORY
# ====================================================

def get_logger(logger_name: str) -> logging.Logger:
    """
    Create and return a logger instance.

    Parameters
    ----------
    logger_name : str
        Module name

    Returns
    -------
    logging.Logger
    """

    logger = logging.getLogger(logger_name)

    logger.setLevel(logging.INFO)

    return logger


# ====================================================
# PROJECT LOGGER
# ====================================================

project_logger = get_logger("TeleSentry")
