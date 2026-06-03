"""
====================================================
TeleSentry AI
Dataset Overview Dashboard
====================================================
"""

import streamlit as st
import pandas as pd
import plotly.express as px

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Dataset Overview",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dataset Overview")

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_dataset():

    df = pd.read_csv(
        "data/synthetic/generated_dataset.csv"
    )

    return df


df = load_dataset()
# ==================================================
# BASIC STATS
# ==================================================

total_records = len(df)

fraud_count = (
    df["label"]
    .eq("FRAUD")
    .sum()
)

legitimate_count = (
    df["label"]
    .eq("LEGITIMATE")
    .sum()
)

fraud_percentage = (
    fraud_count /
    total_records
) * 100

# ==================================================
# METRICS
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Records",
        f"{total_records:,}"
    )

with col2:

    st.metric(
        "Fraud Records",
        f"{fraud_count:,}"
    )

with col3:

    st.metric(
        "Fraud %",
        f"{fraud_percentage:.2f}%"
    )
# ==================================================
# LABEL DISTRIBUTION
# ==================================================

st.markdown("---")

st.subheader(
    "Fraud Distribution"
)

label_counts = (
    df["label"]
    .value_counts()
    .reset_index()
)

label_counts.columns = [
    "Label",
    "Count"
]

fig = px.pie(
    label_counts,
    names="Label",
    values="Count",
    title="Fraud vs Legitimate Users"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
# ==================================================
# USER TYPE DISTRIBUTION
# ==================================================

st.markdown("---")

st.subheader(
    "User Type Distribution"
)

user_type_counts = (
    df["userType"]
    .value_counts()
    .reset_index()
)

user_type_counts.columns = [
    "User Type",
    "Count"
]

fig = px.bar(
    user_type_counts,
    x="User Type",
    y="Count",
    title="User Profile Distribution"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
# ==================================================
# OPERATOR DISTRIBUTION
# ==================================================

st.markdown("---")

st.subheader(
    "Operator Distribution"
)

operator_counts = (
    df["operator"]
    .value_counts()
    .reset_index()
)

operator_counts.columns = [
    "Operator",
    "Count"
]

fig = px.bar(
    operator_counts,
    x="Operator",
    y="Count",
    title="Telecom Operator Distribution"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
