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
gender = st.sidebar.selectbox(
    "Gender Code",
    [1, 2],
    format_func=lambda x: f"{x} (Female)" if x == 1 else f"{x} (Male)",
)
height = st.sidebar.slider("Height (cm)", 120, 220, 165)
weight = st.sidebar.slider("Weight (kg)", 35, 180, 70)
systolic_bp = st.sidebar.slider("Systolic BP (ap_hi)", 80, 240, 125)
diastolic_bp = st.sidebar.slider("Diastolic BP (ap_lo)", 50, 160, 82)
cholesterol = st.sidebar.selectbox(
    "Cholesterol",
    [1, 2, 3],
    format_func=lambda x: {
        1: "Normal",
        2: "Above Normal",
        3: "Well Above Normal",
    }[x],
)
gluc = st.sidebar.selectbox(
    "Glucose",
    [1, 2, 3],
    format_func=lambda x: {
        1: "Normal",
        2: "Above Normal",
        3: "Well Above Normal",
    }[x],
)
smoke = st.sidebar.selectbox(
    "Smoker", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
)
alco = st.sidebar.selectbox(
    "Alcohol Intake", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
)
active = st.sidebar.selectbox(
    "Physically Active", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
)

bmi = round(weight / ((height / 100) ** 2), 2)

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

  if st.button("Stratify Risk & Explain"):
    if hasattr(model, "predict_proba"):
      prob = float(model.predict_proba(input_df)[0][1])
    else:
      prob = float(model.predict(input_df)[0])

    risk_tier = "HIGH RISK" if prob >= 0.5 else "LOW / MODERATE RISK"

    col1, col2, col3 = st.columns(3)
    col1.metric("Cardiovascular Risk Score", f"{prob:.1%}")
    col2.metric("Triage Priority", risk_tier)
    col3.metric("Calculated BMI", f"{bmi:.2f}")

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

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#d9534f" if v > 0 else "#2b8cbe" for v in vals]
    ax.barh(feature_order, vals, color=colors)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("SHAP Value (Impact on Risk Prediction)")
    ax.set_title("SHAP Feature Contributions")
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("🔬 Dynamic Model & Feature Telemetry", expanded=False):
      pulse_pressure = systolic_bp - diastolic_bp
      bmi_status = (
          "Underweight (<18.5)"
          if bmi < 18.5
          else (
              "Normal (18.5–24.9)"
              if bmi < 25
              else (
                  "Overweight (25.0–29.9)"
                  if bmi < 30
                  else "Obese (30.0+)"
              )
          )
      )
      bp_flag = (
          "Elevated / High BP"
          if (systolic_bp >= 130 or diastolic_bp >= 85)
          else "Within Standard Range"
      )

      t1, t2, t3 = st.columns(3)
      t1.metric("Model Class", type(model).__name__)
      t2.metric("Pulse Pressure", f"{pulse_pressure} mmHg")
      t3.metric("BMI Category", bmi_status)

      st.markdown(f"**Hemodynamic Status:** `{bp_flag}`")
      st.markdown("**Active 12-Feature Schema:**")
      st.code(", ".join(feature_order), language="text")

      shap_df = pd.DataFrame({"Feature": feature_order, "SHAP Value": vals})
      shap_df["Abs Impact"] = shap_df["SHAP Value"].abs()
      shap_df = shap_df.sort_values("Abs Impact", ascending=False)

      top_pos = shap_df[shap_df["SHAP Value"] > 0].head(3)
      top_neg = shap_df[shap_df["SHAP Value"] < 0].head(3)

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

except FileNotFoundError:
  st.warning(
      "`triage_model.pkl` was not found in the repository root yet. Upload"
      " `triage_model.pkl` to enable live model inference and SHAP"
      " explanations."
  )
except Exception as e:
  st.error(f"Error running model/SHAP: {e}")
