import streamlit as st
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier

# -------------------------------------
# 1️⃣ Load your trained model
# -------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("xgb_churn_model.pkl")
    return model

model = load_model()

# -------------------------------------
# 2️⃣ Page configuration
# -------------------------------------
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="centered")
st.title("📊 Customer Churn Prediction App")
st.write("This app predicts whether a customer is **likely to leave** or **stay** based on their profile data.")
st.markdown("---")

# -------------------------------------
# 3️⃣ Sidebar inputs
# -------------------------------------
st.sidebar.header("🧩 Enter Customer Information")

def user_input_features():
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
    partner = st.sidebar.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Has Dependents", ["Yes", "No"])
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 0, 150, 70)
    total_charges = st.sidebar.number_input("Total Charges ($)", 0, 8000, 1500)
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "None"])
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method = st.sidebar.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])

    data = {
        "gender": gender,
        "Senior_Citizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "Monthly_Charges": monthly_charges,
        "Total_Charges": total_charges,
        "Internet_Service": internet_service,
        "Contract": contract,
        "Payment_Method": payment_method,
        "Paperless_Billing": paperless_billing
    }

    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

st.write("### 🧾 Input Summary")
st.dataframe(input_df)

# -------------------------------------
# 4️⃣ Preprocessing to match training encoding
# -------------------------------------
# Dummy encoding (same structure as training)
input_encoded = pd.get_dummies(input_df)

# Align with training columns
train_columns = model.get_booster().feature_names
for col in train_columns:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

input_encoded = input_encoded[train_columns]

# -------------------------------------
# 5️⃣ Predict churn
# -------------------------------------
threshold = 0.8  # Optimized threshold found during tuning
proba = model.predict_proba(input_encoded)[:, 1][0]
prediction = 1 if proba >= threshold else 0

# -------------------------------------
# 6️⃣ Display result
# -------------------------------------
st.markdown("---")
st.subheader("🔍 Prediction Result")

if prediction == 1:
    st.error(f"⚠️ This customer is **likely to leave** (Churn).")
    st.metric("Probability of Leaving", f"{proba*100:.1f}%")
else:
    st.success(f"✅ This customer is **likely to stay**.")
    st.metric("Probability of Leaving", f"{proba*100:.1f}%")

st.markdown("---")
st.caption("Model: Optimized XGBoost | Threshold = 0.8 | Developed by Youness Hassib 🚀")
