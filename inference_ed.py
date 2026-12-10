"""
Inference code for the ED wait-time model.

I'm keeping this separate from my notebooks on purpose (per the brief's requirement
to separate inference code from notebook experimentation) - the Streamlit app imports
from here, rather than duplicating model-loading or feature-engineering logic.
"""

import joblib
import pandas as pd

from features_ed import add_engineered_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES

MODEL_PATH = "models/ed_final_model.joblib"

# Allowed values for categorical inputs - used both for building the Streamlit
# form and for validating any input before it reaches the model.
DEPARTMENTS = ["Emergency", "Maternity", "Outpatient - General", "Pediatrics", "Surgery Referral"]
GENDERS = ["Female", "Male"]
DAY_TYPES = ["Weekday", "Weekend"]
SEASONS = ["Early Rainy", "Harmattan/Dry", "Peak Rainy"]
CHIEF_COMPLAINTS = [
    "Abdominal pain", "Asthma exacerbation", "Back pain", "Cardiac arrest", "Chest pain",
    "Difficulty breathing", "High fever", "High fever with confusion", "Mild fever",
    "Minor cold symptoms", "Minor laceration", "Moderate fracture", "Persistent vomiting",
    "Prescription refill", "Routine checkup", "Severe bleeding", "Severe respiratory distress",
    "Severe trauma", "Sprain", "Stroke symptoms", "UTI symptoms", "Unresponsive patient",
    "Wound dressing change", "Unknown",
]
TRIAGE_PRIORITIES = [1, 2, 3, 4, 5]


def load_model(model_path: str = MODEL_PATH):
    """Loads the saved final pipeline (preprocessing + tuned XGBoost)."""
    return joblib.load(model_path)


def validate_inputs(raw: dict) -> list:
    """
    Checks a dict of raw form inputs for obviously invalid values before they
    ever reach the model. Returns a list of human-readable error messages -
    an empty list means the input is valid.
    """
    errors = []

    if not (0 <= raw.get("age", -1) <= 120):
        errors.append("Age must be between 0 and 120.")

    if raw.get("gender") not in GENDERS:
        errors.append(f"Gender must be one of: {', '.join(GENDERS)}.")

    if raw.get("department") not in DEPARTMENTS:
        errors.append(f"Department must be one of: {', '.join(DEPARTMENTS)}.")

    if raw.get("triage_priority") not in TRIAGE_PRIORITIES:
        errors.append("Triage priority must be an integer from 1 (most urgent) to 5 (least urgent).")

    if not (0 <= raw.get("staff_on_duty", -1) <= 50):
        errors.append("Staff on duty must be between 0 and 50.")

    if not (0 <= raw.get("patients_in_queue_at_arrival", -1) <= 200):
        errors.append("Patients in queue must be between 0 and 200.")

    if not (0 <= raw.get("registration_time_minutes", -1) <= 120):
        errors.append("Registration time must be between 0 and 120 minutes.")

    if not (0 <= raw.get("triage_time_minutes", -1) <= 120):
        errors.append("Triage time must be between 0 and 120 minutes.")

    if not (0 <= raw.get("arrival_hour", -1) <= 23):
        errors.append("Arrival hour must be between 0 and 23.")

    if raw.get("day_type") not in DAY_TYPES:
        errors.append(f"Day type must be one of: {', '.join(DAY_TYPES)}.")

    if raw.get("season") not in SEASONS:
        errors.append(f"Season must be one of: {', '.join(SEASONS)}.")

    if raw.get("chief_complaint") not in CHIEF_COMPLAINTS:
        errors.append("Chief complaint must be selected from the provided list.")

    return errors


def predict_wait_time(model, raw: dict) -> float:
    """
    Takes a validated dict of raw inputs (matching the columns the model was
    trained on, before engineered features are added), applies the exact same
    feature engineering used in training, and returns the predicted wait time
    in minutes.
    """
    df = pd.DataFrame([raw])
    df = add_engineered_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    prediction = model.predict(X)[0]
    # Predictions can occasionally go slightly negative (a known limitation of
    # the underlying regression model, documented in the explainability notebook) -
    # clipping at 0 since a negative wait time is not meaningful in practice.
    return max(0.0, float(prediction))
