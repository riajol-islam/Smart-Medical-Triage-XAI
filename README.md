# 🩺 Smart Medical Triage & Risk Stratification System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-medical-triage-xai-tc9cgdtup6xs5wvppjaw5e.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen)
![Explainable AI](https://img.shields.io/badge/XAI-SHAP-orange)
[![GitHub Repo](https://img.shields.io/badge/GitHub-riajol--islam-181717?logo=github)](https://github.com/riajol-islam/Smart-Medical-Triage-XAI)

An interactive **Explainable AI (XAI)** clinical triage web application that estimates cardiovascular risk probability, assigns triage priority (`LOW / MODERATE RISK` vs. `HIGH RISK`), and visualizes per-patient feature attributions using **SHAP** (`TreeExplainer`).

👉 **Live Application:** [https://smart-medical-triage-xai-tc9cgdtup6xs5wvppjaw5e.streamlit.app/](https://smart-medical-triage-xai-tc9cgdtup6xs5wvppjaw5e.streamlit.app/)

---

## ✨ Key Capabilities

* **Real-Time Risk Stratification:** Computes cardiovascular risk percentage and triage priority tier dynamically from patient inputs.
* **Automated BMI Engineering:** Derives `bmi` automatically in real time from `height` (cm) and `weight` (kg) before model inference.
* **Local Explainability (SHAP):** Displays positive (risk-increasing) and negative (risk-decreasing) feature contributions for every individual prediction.
* **Interactive Clinical Controls:** Adjust sliders and selectors in the sidebar to simulate patient profiles and observe risk & explanation shifts immediately.

---

## 🧠 Model Input Schema (12 Features)

The inference pipeline (`app.py`) enforces the exact 12-feature order expected by `triage_model.pkl`:

| # | Feature Name | Source / Type | Description |
| :--- | :--- | :--- | :--- |
| 1 | `age` | Slider | Patient age in years |
| 2 | `gender` | Selectbox | Coded gender indicator |
| 3 | `height` | Slider | Height in centimeters (cm) |
| 4 | `weight` | Slider | Weight in kilograms (kg) |
| 5 | `ap_hi` | Slider | Systolic blood pressure |
| 6 | `ap_lo` | Slider | Diastolic blood pressure |
| 7 | `cholesterol` | Selectbox | Cholesterol level category (`1`–`3`) |
| 8 | `gluc` | Selectbox | Glucose level category (`1`–`3`) |
| 9 | `smoke` | Selectbox | Smoking status (`0` / `1`) |
| 10 | `alco` | Selectbox | Alcohol intake status (`0` / `1`) |
| 11 | `active` | Selectbox | Physical activity status (`0` / `1`) |
| 12 | `bmi` | Engineered | Calculated as $\text{weight} / (\text{height}/100)^2$ |

---

## 🛠️ Tech Stack & Project Structure

* **Frontend & Serving:** Streamlit (`app.py`)
* **Machine Learning & Explainability:** LightGBM, SHAP, Scikit-learn, NumPy, Pandas, Matplotlib, Joblib
* **Repository Layout:**
  * `app.py` — Streamlit UI, feature schema alignment, LightGBM inference, and SHAP plotting
  * `triage_model.pkl` — Serialized trained LightGBM model
  * `requirements.txt` — Python dependencies for Streamlit Community Cloud

---

## 💻 Run Locally

```bash
git clone [https://github.com/riajol-islam/Smart-Medical-Triage-XAI.git](https://github.com/riajol-islam/Smart-Medical-Triage-XAI.git)
cd Smart-Medical-Triage-XAI
pip install -r requirements.txt
streamlit run app.py
