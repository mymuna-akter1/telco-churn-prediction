"""Streamlit app for customer churn risk."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Customer churn risk", layout="centered")
st.title("Customer churn risk")
st.write(
    "Predict the probability that a telecom customer will leave, "
    "and decide whether the retention offer is worth sending."
)

contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox(
    "Payment method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.number_input("Monthly charges", 18.0, 120.0, 70.0, step=0.5)
total = st.number_input(
    "Total charges so far", 0.0, 9000.0, float(tenure * monthly), step=1.0
)

# Remaining columns use fixed sensible defaults for now
row = pd.DataFrame([{
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet,
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": contract,
    "PaperlessBilling": "Yes",
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}])

proba = float(model.predict_proba(row)[0, 1])
threshold = st.slider("Decision threshold", 0.05, 0.90, 0.06, step=0.01)

col1, col2 = st.columns(2)
with col1:
    st.metric("Churn probability", f"{proba:.1%}")
with col2:
    decision = "Contact" if proba >= threshold else "No contact"
    st.metric("Decision at threshold", decision)

st.caption(
    "Demo model trained on the Telco Customer Churn sample dataset. "
    "Numbers are illustrations, not a real forecast."
)