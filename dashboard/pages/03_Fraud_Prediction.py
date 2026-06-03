"""
====================================================
TeleSentry AI
Live Fraud Prediction
====================================================
"""

import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Fraud Prediction",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Live Fraud Prediction")
# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    model_path = (
        Path("saved_models")
        / "random_forest.pkl"
    )

    return joblib.load(
        model_path
    )

model = load_model()
# ==================================================
# USER INPUTS
# ==================================================

st.markdown("---")

st.subheader(
    "Telecom Activity Inputs"
)

col1, col2 = st.columns(2)

with col1:

    avg_duration = st.number_input(
        "Average Call Duration",
        min_value=0.0,
        value=60.0
    )

    call_frequency = st.number_input(
        "Call Frequency",
        min_value=0,
        value=20
    )

    unique_contacts = st.number_input(
        "Unique Contacts",
        min_value=1,
        value=15
    )

with col2:

    avg_distance = st.number_input(
        "Average Call Distance",
        min_value=0.0,
        value=20.0
    )

    circle_diversity = st.number_input(
        "Circle Diversity",
        min_value=1,
        value=2
    )
    # ==================================================
# ENGINEERED FEATURES
# ==================================================

call_intensity = (
    call_frequency *
    avg_duration
)

distance_per_call = (
    avg_distance /
    max(call_frequency, 1)
)

contact_circle_ratio = (
    unique_contacts /
    max(circle_diversity, 1)
)

high_freq_long_distance = int(
    (
        call_frequency > 100
    )
    and
    (
        avg_distance > 100
    )
)

delivery_pattern = int(
    (
        call_frequency > 40
    )
    and
    (
        unique_contacts > 30
    )
)
# ==================================================
# RULE FEATURES
# ==================================================

delivery_partner = int(
    delivery_pattern == 1
)

business_user = int(
    unique_contacts > 80
)

traveler = int(
    (
        avg_distance > 150
    )
    and
    (
        circle_diversity > 3
    )
)

digital_arrest = int(
    (
        avg_duration < 15
    )
    and
    (
        avg_distance > 300
    )
)

mass_calling = int(
    call_frequency > 200
)

long_distance_scam = int(
    avg_distance > 250
)
input_df = pd.DataFrame(
    [{
        "avgDuration": avg_duration,
        "callFrequency": call_frequency,
        "uniqueContacts": unique_contacts,
        "avgCallDistance": avg_distance,
        "circleDiversity": circle_diversity,

        "call_intensity": call_intensity,
        "distance_per_call": distance_per_call,
        "contact_circle_ratio": contact_circle_ratio,
        "high_freq_long_distance": high_freq_long_distance,
        "delivery_pattern": delivery_pattern,

        "delivery_partner": delivery_partner,
        "business_user": business_user,
        "traveler": traveler,
        "digital_arrest": digital_arrest,
        "mass_calling": mass_calling,
        "long_distance_scam": long_distance_scam
    }]
)
# ==================================================
# PREDICTION
# ==================================================

st.markdown("---")

if st.button(
    "Predict Fraud Risk"
):

    prediction = (
        model.predict(
            input_df
        )[0]
    )

    probability = (
        model.predict_proba(
            input_df
        )[0][1]
    )

    if prediction == 1:

        st.error(
            "🚨 FRAUD DETECTED"
        )

    else:

        st.success(
            "✅ LEGITIMATE USER"
        )

    st.metric(
        "Fraud Probability",
        f"{probability:.2%}"
    )
    st.markdown("---")

    st.subheader(
        "Triggered Rules"
    )

    rules = []

    if digital_arrest:
        rules.append(
            "Digital Arrest Pattern"
        )

    if mass_calling:
        rules.append(
            "Mass Calling Pattern"
        )

    if long_distance_scam:
        rules.append(
            "Long Distance Scam Pattern"
        )

    if traveler:
        rules.append(
            "Traveler Pattern"
        )

    if delivery_partner:
        rules.append(
            "Delivery Pattern"
        )

    if len(rules) == 0:

        st.info(
            "No rules triggered."
        )

    else:

        for rule in rules:

            st.warning(
                rule
            )
