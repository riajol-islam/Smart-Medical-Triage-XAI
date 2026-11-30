import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Smart Medical Triage & Risk Stratification",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Smart Medical Triage & Risk Stratification System")
st.caption("Explainable AI (LightGBM + SHAP) for Cardiovascular Risk Assessment")

# Sidebar inputs
st.sidebar.header("Patient Clinical Inputs")
age = st.sidebar.slider("Age (years)", 18, 95, 50)
systolic_bp = st.sidebar.slider("Systolic BP (ap_hi)", 80, 240, 125)
diastolic_bp = st.sidebar.slider("Diastolic BP (ap_lo)", 50, 160, 82)
cholesterol = st.sidebar.selectbox("Cholesterol", [1, 2, 3], format_func=lambda x: {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"}[x])
gluc = st.sidebar.selectbox("Glucose", [1, 2, 3], format_func=lambda x: {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"}[x])
smoke = st.sidebar.selectbox("Smoker", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
alco = st.sidebar.selectbox("Alcohol Intake", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
active = st.sidebar.selectbox("Physically Active", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

input_df = pd.DataFrame([{
    "age": age,
    "ap_hi": systolic_bp,
    "ap_lo": diastolic_bp,
    "cholesterol": cholesterol,
    "gluc": gluc,
    "smoke": smoke,
    "alco": alco,
    "active": active,
}])

st.subheader("Patient Summary")
st.dataframe(input_df, use_container_width=True)

try:
    model = joblib.load("triage_model.pkl")
    st.success("Loaded `triage_model.pkl` successfully.")

    if st.button("Stratify Risk & Explain"):
        prob = float(model.predict_proba(input_df)[0][1]) if hasattr(model, "predict_proba") else float(model.predict(input_df)[0])
        risk_tier = "HIGH RISK" if prob >= 0.5 else "LOW / MODERATE RISK"

        col1, col2 = st.columns(2)
        col1.metric("Cardiovascular Risk Score", f"{prob:.1%}")
        col2.metric("Triage Priority", risk_tier)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)
        vals = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(input_df.columns, vals)
        ax.axvline(0, linestyle="--")
        ax.set_title("SHAP Feature Contributions")
        plt.tight_layout()
        st.pyplot(fig)

except FileNotFoundError:
    st.warning("`triage_model.pkl` was not found in the repository root yet. Upload `triage_model.pkl` to enable live model inference and SHAP explanations.")
except Exception as e:
    st.error(f"Error running model/SHAP: {e}")
