"""
Streamlit prototype: Predictive Healthcare Intelligence

Educational deployment prototype for the capstone project. Combines both
tracks - ED wait-time prediction and ICU sepsis-risk prediction - into one
interface using tabs. Each tab loads its own final model (saved in
06_model_tuning_ed.ipynb and 06_model_tuning_icu.ipynb respectively).

Run locally with:
    streamlit run app/app.py
(run from the project root, so the relative "models/" path resolves correctly)
"""

import sys
import os
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from inference_ed import (
    load_model as load_ed_model,
    validate_inputs as validate_ed_inputs,
    predict_wait_time,
    DEPARTMENTS, GENDERS as ED_GENDERS, DAY_TYPES, SEASONS, CHIEF_COMPLAINTS, TRIAGE_PRIORITIES,
)
from inference_icu import (
    load_model as load_icu_model,
    load_threshold as load_icu_threshold,
    validate_inputs as validate_icu_inputs,
    predict_sepsis_risk,
    GENDERS as ICU_GENDERS,
)

st.set_page_config(page_title="Predictive Healthcare Intelligence", page_icon="🏥", layout="centered")

st.title("🏥 Predictive Healthcare Intelligence")
st.caption("Data Scientist Capstone Project — ED Wait-Time & ICU Sepsis Risk")

st.warning(
    "⚠️ **Educational prototype only.** Both tools below were built as part of a data "
    "science capstone project. Neither is a validated clinical or operational "
    "decision-making tool, and neither should be used to make real staffing, "
    "triage, or patient-care decisions. The ICU model in particular was trained "
    "on a small, synthetic dataset of 180 patients and has not been clinically validated."
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

tab_ed, tab_icu = st.tabs(["🚑 ED Wait-Time", "🩺 ICU Sepsis Risk"])

# ============================================================
# ED WAIT-TIME TAB
# ============================================================
with tab_ed:
    st.subheader("ED Wait-Time Predictor")
    st.markdown(
        "Enter a patient's details **as they would be known right after triage is "
        "completed** — the exact moment this model was designed to predict from."
    )

    @st.cache_resource
    def get_ed_model():
        return load_ed_model(os.path.join(MODELS_DIR, "ed_final_model.joblib"))

    try:
        ed_model = get_ed_model()
        ed_model_loaded = True
    except FileNotFoundError:
        ed_model_loaded = False
        st.error("ED model file not found. Run `06_model_tuning_ed.ipynb` first.")

    with st.form("ed_wait_time_form"):
        col1, col2 = st.columns(2)
        with col1:
            ed_age = st.number_input("Age", min_value=0, max_value=120, value=35, key="ed_age")
            ed_gender = st.selectbox("Gender", ED_GENDERS, key="ed_gender")
            ed_department = st.selectbox("Department", DEPARTMENTS, key="ed_dept")
            ed_complaint = st.selectbox("Chief complaint", CHIEF_COMPLAINTS, key="ed_complaint")
            ed_triage_priority = st.selectbox(
                "Triage priority", TRIAGE_PRIORITIES, key="ed_triage",
                format_func=lambda x: f"{x} ({'most urgent' if x == 1 else 'least urgent' if x == 5 else 'moderate'})",
            )
        with col2:
            ed_staff = st.number_input("Staff on duty", min_value=0, max_value=50, value=8, key="ed_staff")
            ed_queue = st.number_input("Patients in queue at arrival", min_value=0, max_value=200, value=5, key="ed_queue")
            ed_reg_time = st.number_input("Registration time (minutes)", min_value=0.0, max_value=120.0, value=5.0, step=0.5, key="ed_reg")
            ed_triage_time = st.number_input("Triage time (minutes)", min_value=0.0, max_value=120.0, value=8.0, step=0.5, key="ed_tt")

        col3, col4, col5 = st.columns(3)
        with col3:
            ed_hour = st.slider("Arrival hour (24h)", 0, 23, 14, key="ed_hour")
        with col4:
            ed_day_type = st.selectbox("Day type", DAY_TYPES, key="ed_daytype")
        with col5:
            ed_season = st.selectbox("Season", SEASONS, key="ed_season")

        ed_submitted = st.form_submit_button("Predict wait time", disabled=not ed_model_loaded)

    if ed_submitted:
        ed_raw_input = {
            "age": ed_age, "gender": ed_gender, "department": ed_department,
            "chief_complaint": ed_complaint, "triage_priority": ed_triage_priority,
            "staff_on_duty": ed_staff, "patients_in_queue_at_arrival": ed_queue,
            "registration_time_minutes": ed_reg_time, "triage_time_minutes": ed_triage_time,
            "arrival_hour": ed_hour, "day_type": ed_day_type, "season": ed_season,
        }
        ed_errors = validate_ed_inputs(ed_raw_input)

        if ed_errors:
            st.error("Please fix the following before predicting:")
            for e in ed_errors:
                st.write(f"- {e}")
        else:
            ed_prediction = predict_wait_time(ed_model, ed_raw_input)
            st.success(f"### Predicted wait time to provider: **{ed_prediction:.1f} minutes**")
            ratio = ed_queue / (ed_staff + 1)
            st.caption(f"Computed queue-to-staff ratio: {ratio:.2f}")

    with st.expander("ℹ️ ED model metadata"):
        st.markdown(
            """
            - **Model type:** Tuned XGBoost Regressor
            - **Final test-set performance:** MAE 6.82 min · RMSE 8.60 min · R² 0.86
            - **Top features:** triage priority, queue-to-staff ratio, patients in queue
            """
        )

# ============================================================
# ICU SEPSIS RISK TAB
# ============================================================
with tab_icu:
    st.subheader("ICU Sepsis Risk Predictor")
    st.markdown(
        "Enter a patient's **early ICU vitals and labs** (the first full panel available "
        "after admission) — the assumed prediction point this model was built around."
    )

    @st.cache_resource
    def get_icu_model():
        return load_icu_model(os.path.join(MODELS_DIR, "icu_final_model.joblib"))

    @st.cache_resource
    def get_icu_threshold():
        return load_icu_threshold(os.path.join(MODELS_DIR, "icu_final_threshold.txt"))

    try:
        icu_model = get_icu_model()
        icu_threshold = get_icu_threshold()
        icu_model_loaded = True
    except FileNotFoundError:
        icu_model_loaded = False
        st.error("ICU model file not found. Run `06_model_tuning_icu.ipynb` first.")

    with st.form("icu_sepsis_form"):
        col1, col2 = st.columns(2)
        with col1:
            icu_age = st.number_input("Age", min_value=0, max_value=120, value=55, key="icu_age")
            icu_gender = st.selectbox("Gender", ICU_GENDERS, key="icu_gender")
            icu_hr = st.number_input("Heart rate (bpm)", min_value=20, max_value=250, value=85, key="icu_hr")
            icu_sbp = st.number_input("Systolic BP (mmHg)", min_value=40, max_value=260, value=120, key="icu_sbp")
            icu_rr = st.number_input("Respiratory rate (breaths/min)", min_value=4, max_value=60, value=18, key="icu_rr")
            icu_temp = st.number_input("Temperature (°C)", min_value=30.0, max_value=43.0, value=37.0, step=0.1, key="icu_temp")
        with col2:
            icu_spo2 = st.number_input("SpO2 (%)", min_value=50.0, max_value=100.0, value=97.0, step=0.1, key="icu_spo2")
            icu_wbc = st.number_input("WBC (10e9/L)", min_value=0.0, max_value=50.0, value=8.0, step=0.1, key="icu_wbc")
            icu_lactate = st.number_input("Lactate (mmol/L)", min_value=0.0, max_value=20.0, value=1.4, step=0.1, key="icu_lactate")
            icu_creat = st.number_input("Creatinine (mg/dL)", min_value=0.0, max_value=15.0, value=1.0, step=0.1, key="icu_creat")
            icu_plt = st.number_input("Platelets (10e9/L)", min_value=0.0, max_value=800.0, value=230.0, step=1.0, key="icu_plt")
            icu_gcs = st.number_input("GCS score", min_value=3, max_value=15, value=15, key="icu_gcs")

        icu_uo = st.number_input("Urine output (mL/kg/hr)", min_value=0.0, max_value=5.0, value=1.2, step=0.1, key="icu_uo")

        icu_submitted = st.form_submit_button("Predict sepsis risk", disabled=not icu_model_loaded)

    if icu_submitted:
        icu_raw_input = {
            "age": icu_age, "gender": icu_gender, "heart_rate_bpm": icu_hr,
            "systolic_bp_mmhg": icu_sbp, "respiratory_rate_bpm": icu_rr,
            "temperature_c": icu_temp, "spo2_percent": icu_spo2, "wbc_10e9_l": icu_wbc,
            "lactate_mmol_l": icu_lactate, "creatinine_mg_dl": icu_creat,
            "platelets_10e9_l": icu_plt, "gcs_score": icu_gcs, "urine_output_ml_kg_hr": icu_uo,
        }
        icu_errors = validate_icu_inputs(icu_raw_input)

        if icu_errors:
            st.error("Please fix the following before predicting:")
            for e in icu_errors:
                st.write(f"- {e}")
        else:
            result = predict_sepsis_risk(icu_model, icu_threshold, icu_raw_input)

            if result["flagged"]:
                st.error(f"### ⚠️ Elevated sepsis risk — probability: **{result['probability']:.1%}**")
            else:
                st.success(f"### Low sepsis risk — probability: **{result['probability']:.1%}**")

            st.caption(
                f"Decision threshold: {icu_threshold:.2f} · "
                f"Computed shock index (HR/SBP): {result['shock_index']:.2f}"
            )
            st.info(
                "Remember: at this threshold, the model catches about 70% of real sepsis "
                "cases in testing, with roughly 1 false alarm for every 2 true alerts. "
                "This is a screening aid, not a diagnosis."
            )

    with st.expander("ℹ️ ICU model metadata"):
        st.markdown(
            """
            - **Model type:** Tuned, class-weighted Decision Tree (chosen partly for its
              interpretability — the full tree logic is inspectable, unlike an ensemble model)
            - **Decision threshold:** 0.50 (chosen deliberately over a lower, alarm-heavy
              threshold — see `06_model_tuning_icu.ipynb` for the full reasoning)
            - **Final test-set performance:** Recall 0.70 · Precision 0.33 · F1 0.45 · ROC-AUC 0.68
            - **Top features:** lactate, heart rate, shock index, GCS score
            - **Known limitation:** trained on only 180 synthetic patients — treat all
              outputs as illustrative, not clinically validated
            """
        )

st.divider()
st.caption(
    "Predictive Healthcare Intelligence Capstone. Educational prototype. "
    "Not for clinical or operational use."
)
