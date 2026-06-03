"""
====================================================
TeleSentry AI Dashboard
====================================================
Main Dashboard Entry Point
====================================================
"""

import streamlit as st

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="TeleSentry AI",
    page_icon="📡",
    layout="wide"
)

# ==================================================
# HEADER
# ==================================================

st.title("📡 TeleSentry AI")

st.subheader(
    "Telecom Fraud Detection & Explainability Platform"
)

# ==================================================
# PROJECT DESCRIPTION
# ==================================================

st.markdown(
    """
    TeleSentry AI is an end-to-end telecom fraud
    detection platform that combines:

    - Rule-Based Fraud Intelligence
    - Isolation Forest Anomaly Detection
    - Random Forest Classification
    - SHAP Explainability

    Developed as a complete MLOps-ready fraud
    detection system.
    """
)

# ==================================================
# DASHBOARD OVERVIEW
# ==================================================

st.markdown("---")

st.header("System Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Models",
        "2"
    )

with col2:

    st.metric(
        "Detection Layers",
        "3"
    )

with col3:

    st.metric(
        "Explainability",
        "SHAP"
    )

# ==================================================
# FEATURES
# ==================================================

st.markdown("---")

st.header("Modules")

st.markdown(
    """
    ### Dataset Overview
    Explore telecom fraud datasets.

    ### Model Analytics
    Evaluate model performance.

    ### Fraud Prediction
    Perform live predictions.

    ### Rule Engine
    Inspect fraud detection rules.

    ### SHAP Explainability
    Understand model decisions.
    """
)

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "TeleSentry AI | Built by Satvik Jambagi"
)
