import json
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

# Default patient state initialization
defaults = {
    "age": 50,
    "gender": 1,
    "height": 165,
    "weight": 70,
    "ap_hi": 125,
    "ap_lo": 82,
    "cholesterol": 1,
    "gluc": 1,
    "smoke": 0,
    "alco": 0,
    "active": 0,
    "threshold": 0.50,
}

for k, v in defaults.items():
  if k not in st.session_state:
    st.session_state[k] = v


def apply_preset(preset_name: str):
  if preset_name == "baseline":
    st.session_state.update({
        "age": 50,
        "gender": 1,
        "height": 165,
        "weight": 70,
        "ap_hi": 125,
        "ap_lo": 82,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 0,
    })
  elif preset_name == "high_risk":
    st.session_state.update({
        "age": 67,
        "gender": 2,
        "height": 168,
        "weight": 92,
        "ap_hi": 165,
        "ap_lo": 102,
        "cholesterol": 3,
        "gluc": 2,
        "smoke": 1,
        "alco": 0,
        "active": 0,
    })
  elif preset_name == "healthy_active":
    st.session_state.update({
        "age": 34,
        "gender": 1,
        "height": 166,
        "weight": 58,
        "ap_hi": 112,
        "ap_lo": 74,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
    })


# Quick scenario presets bar
st.markdown("**⚡ Quick Clinical Scenario Presets:**")
p1, p2, p3 = st.columns(3)
with p1:
  st.button(
      "📋 Baseline Profile",
      on_click=apply_preset,
      args=("baseline",),
      use_container_width=True,
  )
with p2:
  st.button(
      "🚨 High-Risk Profile",
      on_click=apply_preset,
      args=("high_risk",),
      use_container_width=True,
  )
with p3:
  st.button(
      "🏃 Active & Low-Risk Profile",
      on_click=apply_preset,
      args=("healthy_active",),
      use_container_width=True,
  )

# Sidebar inputs bound to session_state
st.sidebar.header("Patient Clinical Inputs")
age = st.sidebar.slider("Age (years)", 18, 95, key="age")
gender = st.sidebar.selectbox(
    "Gender Code",
    [1, 2],
    key="gender",
    format_func=lambda x: f"{x} (Female)" if x == 1 else f"{x} (Male)",
)
height = st.sidebar.slider("Height (cm)", 120, 220, key="height")
weight = st.sidebar.slider("Weight (kg)", 35, 180, key="weight")
systolic_bp = st.sidebar.slider("Systolic BP (ap_hi)", 80, 240, key="ap_hi")
diastolic_bp = st.sidebar.slider("Diastolic BP (ap_lo)", 50, 160, key="ap_lo")
cholesterol = st.sidebar.selectbox(
    "Cholesterol",
    [1, 2, 3],
    key="cholesterol",
    format_func=lambda x: {
        1: "Normal",
        2: "Above Normal",
        3: "Well Above Normal",
    }[x],
)
gluc = st.sidebar.selectbox(
    "Glucose",
    [1, 2, 3],
    key="gluc",
    format_func=lambda x: {
        1: "Normal",
        2: "Above Normal",
        3: "Well Above Normal",
    }[x],
)
smoke = st.sidebar.selectbox(
    "Smoker",
    [0, 1],
    key="smoke",
    format_func=lambda x: "Yes" if x == 1 else "No",
)
alco = st.sidebar.selectbox(
    "Alcohol Intake",
    [0, 1],
    key="alco",
    format_func=lambda x: "Yes" if x == 1 else "No",
)
active = st.sidebar.selectbox(
    "Physically Active",
    [0, 1],
    key="active",
    format_func=lambda x: "Yes" if x == 1 else "No",
)

st.sidebar.divider()
st.sidebar.subheader("Triage Sensitivity")
threshold = st.sidebar.slider(
    "High-Risk Probability Threshold", 0.20, 0.80, step=0.05, key="threshold"
)

bmi = round(weight / ((height / 100) ** 2), 2)
pulse_pressure = systolic_bp - diastolic_bp
bmi_status = (
    "Underweight (<18.5)"
    if bmi < 18.5
    else (
        "Normal (18.5–24.9)"
        if bmi < 25
        else "Overweight (25.0–29.9)" if bmi < 30 else "Obese (30.0+)"
    )
)
bp_flag = (
    "Elevated / High BP"
    if (systolic_bp >= 130 or diastolic_bp >= 85)
    else "Within Standard Range"
)

# Exact 12-feature order matching training data
feature_order = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "bmi",
]

input_df = pd.DataFrame([{
    "age": age,
    "gender": gender,
    "height": height,
    "weight": weight,
    "ap_hi": systolic_bp,
    "ap_lo": diastolic_bp,
    "cholesterol": cholesterol,
    "gluc": gluc,
    "smoke": smoke,
    "alco": alco,
    "active": active,
    "bmi": bmi,
}])[feature_order]

st.subheader("Patient Summary")
st.dataframe(input_df, use_container_width=True)

try:
  model = joblib.load("triage_model.pkl")
  st.success("Loaded `triage_model.pkl` successfully.")

  if st.button("Stratify Risk & Explain", type="primary"):
    if hasattr(model, "predict_proba"):
      prob = float(model.predict_proba(input_df)[0][1])
    else:
      prob = float(model.predict(input_df)[0])

    risk_tier = "HIGH RISK" if prob >= threshold else "LOW / MODERATE RISK"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cardiovascular Risk Score", f"{prob:.1%}")
    col2.metric("Triage Priority", risk_tier)
    col3.metric("Calculated BMI", f"{bmi:.2f}")
    col4.metric("Active Threshold", f"{threshold:.0%}")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    if isinstance(shap_values, list):
      vals = np.array(shap_values[1])[0]
    else:
      arr = np.array(shap_values)
      if arr.ndim == 3:
        vals = arr[0, :, 1] if arr.shape[-1] > 1 else arr[0, :, 0]
      else:
        vals = arr[0]

    shap_df = pd.DataFrame({
        "Feature": feature_order,
        "SHAP Value": vals,
    })
    shap_df["Abs Impact"] = shap_df["SHAP Value"].abs()
    shap_df = shap_df.sort_values("Abs Impact", ascending=False)

    top_pos = shap_df[shap_df["SHAP Value"] > 0].head(3)
    top_neg = shap_df[shap_df["SHAP Value"] < 0].head(3)

    pos_names = (
        ", ".join(top_pos["Feature"].tolist()) if not top_pos.empty else "none"
    )
    neg_names = (
        ", ".join(top_neg["Feature"].tolist()) if not top_neg.empty else "none"
    )

    st.info(
        f"**Clinical Summary:** At a threshold of **{threshold:.0%}**, the"
        f" estimated cardiovascular risk is **{prob:.1%}** (**{risk_tier}**)"
        f" with a BMI of **{bmi:.2f}** (*{bmi_status}*) and pulse pressure of"
        f" **{pulse_pressure} mmHg**. Primary risk-increasing factors:"
        f" **{pos_names}**; primary risk-decreasing factors: **{neg_names}**."
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#d9534f" if v > 0 else "#2b8cbe" for v in vals]
    ax.barh(feature_order, vals, color=colors)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("SHAP Value (Impact on Risk Prediction)")
    ax.set_title("SHAP Feature Contributions")
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("🔬 Dynamic Model & Feature Telemetry", expanded=False):
      t1, t2, t3 = st.columns(3)
      t1.metric("Model Class", type(model).__name__)
      t2.metric("Pulse Pressure", f"{pulse_pressure} mmHg")
      t3.metric("BMI Category", bmi_status)

      st.markdown(f"**Hemodynamic Status:** `{bp_flag}`")
      st.markdown("**Active 12-Feature Schema:**")
      st.code(", ".join(feature_order), language="text")

      c_pos, c_neg = st.columns(2)
      with c_pos:
        st.markdown("**🔺 Top Risk-Increasing Drivers**")
        if not top_pos.empty:
          st.dataframe(
              top_pos[["Feature", "SHAP Value"]],
              hide_index=True,
              use_container_width=True,
          )
        else:
          st.caption("No positive SHAP drivers for this input.")

      with c_neg:
        st.markdown("**🔹 Top Risk-Decreasing Drivers**")
        if not top_neg.empty:
          st.dataframe(
              top_neg[["Feature", "SHAP Value"]],
              hide_index=True,
              use_container_width=True,
          )
        else:
          st.caption("No negative SHAP drivers for this input.")

    report_payload = {
        "model_class": type(model).__name__,
        "risk_probability": round(prob, 4),
        "triage_priority": risk_tier,
        "threshold": threshold,
        "pulse_pressure_mmhg": pulse_pressure,
        "bmi_category": bmi_status,
        "hemodynamic_status": bp_flag,
        "inputs": input_df.iloc[0].to_dict(),
        "shap_contributions": {
            row["Feature"]: round(float(row["SHAP Value"]), 5)
            for _, row in shap_df.iterrows()
        },
    }

    st.download_button(
        label="⬇️ Download Triage Report (JSON)",
        data=json.dumps(report_payload, indent=2),
        file_name="triage_assessment_report.json",
        mime="application/json",
    )

except FileNotFoundError:
  st.warning(
      "`triage_model.pkl` was not found in the repository root yet. Upload"
      " `triage_model.pkl` to enable live model inference and SHAP"
      " explanations."
  )
except Exception as e:
  st.error(f"Error running model/SHAP: {e}")
