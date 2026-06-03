"""
====================================================
TeleSentry AI
Rule Engine Analytics
====================================================
"""

import streamlit as st
import pandas as pd
import plotly.express as px

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Rule Engine Analysis",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Rule Engine Analytics")
# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        "data/processed/train.csv"
    )

df = load_dataset()
# ==================================================
# RULE COUNTS
# ==================================================

st.markdown("---")

st.subheader(
    "Rule Trigger Statistics"
)

rule_counts = {
    "Delivery Partner":
        int(df["delivery_partner"].sum()),

    "Business User":
        int(df["business_user"].sum()),

    "Traveler":
        int(df["traveler"].sum()),

    "Digital Arrest":
        int(df["digital_arrest"].sum()),

    "Mass Calling":
        int(df["mass_calling"].sum()),

    "Long Distance Scam":
        int(df["long_distance_scam"].sum())
}

rule_df = pd.DataFrame({
    "Rule":
        list(rule_counts.keys()),

    "Count":
        list(rule_counts.values())
})
col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Digital Arrest",
        rule_counts["Digital Arrest"]
    )

with col2:

    st.metric(
        "Mass Calling",
        rule_counts["Mass Calling"]
    )

with col3:

    st.metric(
        "Long Distance Scam",
        rule_counts["Long Distance Scam"]
    )
    st.markdown("---")

st.subheader(
    "Rule Trigger Distribution"
)

fig = px.bar(
    rule_df,
    x="Rule",
    y="Count",
    title="Fraud Rule Activations"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
st.markdown("---")

st.subheader(
    "Risk Category Distribution"
)

risk_df = (
    df["risk_category"]
    .value_counts()
    .reset_index()
)

risk_df.columns = [
    "Risk Category",
    "Count"
]

fig = px.pie(
    risk_df,
    names="Risk Category",
    values="Count",
    title="Risk Category Breakdown"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
st.markdown("---")

st.subheader(
    "Fraud Detection by Rule"
)

rule_columns = [
    "delivery_partner",
    "business_user",
    "traveler",
    "digital_arrest",
    "mass_calling",
    "long_distance_scam"
]

correlation_data = []

for rule in rule_columns:

    fraud_matches = len(
        df[
            (df[rule] == 1)
            &
            (df["label"] == "FRAUD")
        ]
    )

    correlation_data.append({
        "Rule": rule,
        "Fraud Matches": fraud_matches
    })

correlation_df = pd.DataFrame(
    correlation_data
)

fig = px.bar(
    correlation_df,
    x="Rule",
    y="Fraud Matches",
    title="Fraud Records Triggered by Rules"
)

st.plotly_chart(
    fig,
    use_container_width=True
)
