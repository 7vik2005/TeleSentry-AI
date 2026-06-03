"""
====================================================
TeleSentry AI
SHAP Explainability Dashboard
====================================================
"""

import streamlit as st
import pandas as pd
from PIL import Image

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="SHAP Explainability",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 SHAP Explainability")
# ==================================================
# LOAD SHAP FILES
# ==================================================

@st.cache_data
def load_shap_importance():

    return pd.read_csv(
        "reports/shap_feature_importance.csv"
    )

importance_df = load_shap_importance()
# ==================================================
# TOP FEATURES
# ==================================================

st.subheader(
    "Top Fraud Indicators"
)

st.dataframe(
    importance_df.head(10),
    use_container_width=True
)
# ==================================================
# SHAP SUMMARY
# ==================================================

st.markdown("---")

st.subheader(
    "SHAP Summary Plot"
)

summary_image = Image.open(
    "reports/shap_summary.png"
)

st.image(
    summary_image,
    use_container_width=True
)
# ==================================================
# SHAP BAR PLOT
# ==================================================

st.markdown("---")

st.subheader(
    "Global Feature Importance"
)

bar_image = Image.open(
    "reports/shap_bar_plot.png"
)

st.image(
    bar_image,
    use_container_width=True
)
# ==================================================
# SHAP WATERFALL
# ==================================================

st.markdown("---")

st.subheader(
    "Fraud Prediction Explanation"
)

waterfall_image = Image.open(
    "reports/shap_waterfall.png"
)

st.image(
    waterfall_image,
    use_container_width=True
)
# ==================================================
# INTERPRETATION
# ==================================================

st.markdown("---")

st.subheader(
    "How to Interpret SHAP"
)

st.info(
    """
    SHAP (SHapley Additive Explanations)
    explains how each feature contributes
    to the final fraud prediction.

    Positive SHAP values push a prediction
    toward FRAUD.

    Negative SHAP values push a prediction
    toward LEGITIMATE.

    Higher absolute SHAP values indicate
    stronger influence on model decisions.
    """
)
# ==================================================
# FEATURE RANKING
# ==================================================

st.markdown("---")

st.subheader(
    "Top 10 SHAP Features"
)

st.bar_chart(
    importance_df
    .head(10)
    .set_index("Feature")
)
