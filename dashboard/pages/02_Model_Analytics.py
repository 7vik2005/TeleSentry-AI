"""
====================================================
TeleSentry AI
Model Analytics Dashboard
====================================================
"""

import streamlit as st
import pandas as pd
from PIL import Image

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Model Analytics",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Model Analytics")
# ==================================================
# LOAD REPORT
# ==================================================

@st.cache_data
def load_report():

    return pd.read_csv(
        "reports/evaluation_report.csv",
        index_col=0
    )

report_df = load_report()
# ==================================================
# METRICS
# ==================================================

accuracy = report_df.loc[
    "accuracy",
    "precision"
]

fraud_precision = report_df.loc[
    "1",
    "precision"
]

fraud_recall = report_df.loc[
    "1",
    "recall"
]

fraud_f1 = report_df.loc[
    "1",
    "f1-score"
]

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{accuracy:.4f}"
    )

with col2:
    st.metric(
        "Precision",
        f"{fraud_precision:.4f}"
    )

with col3:
    st.metric(
        "Recall",
        f"{fraud_recall:.4f}"
    )

with col4:
    st.metric(
        "F1 Score",
        f"{fraud_f1:.4f}"
    )
    # ==================================================
# CONFUSION MATRIX
# ==================================================

st.markdown("---")

st.subheader(
    "Confusion Matrix"
)

cm_image = Image.open(
    "reports/confusion_matrix.png"
)

st.image(
    cm_image,
    use_container_width=True
)
# ==================================================
# ROC CURVE
# ==================================================

st.markdown("---")

st.subheader(
    "ROC Curve"
)

roc_image = Image.open(
    "reports/roc_curve.png"
)

st.image(
    roc_image,
    use_container_width=True
)
# ==================================================
# PR CURVE
# ==================================================

st.markdown("---")

st.subheader(
    "Precision Recall Curve"
)

pr_image = Image.open(
    "reports/precision_recall_curve.png"
)

st.image(
    pr_image,
    use_container_width=True
)
# ==================================================
# FEATURE IMPORTANCE
# ==================================================

st.markdown("---")

st.subheader(
    "Feature Importance"
)

feature_image = Image.open(
    "reports/feature_importance.png"
)

st.image(
    feature_image,
    use_container_width=True
)
# ==================================================
# LEADERBOARD
# ==================================================

st.markdown("---")

st.subheader(
    "Model Leaderboard"
)

leaderboard_df = pd.read_csv(
    "reports/model_comparison.csv"
)

st.dataframe(
    leaderboard_df,
    use_container_width=True
)
