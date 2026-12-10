"""
Inference code for the ICU sepsis-risk model.

Same pattern as inference_ed.py - kept separate from the notebooks so the
Streamlit app has one source of truth for loading, validating, and running
this model.
"""

import joblib
import pandas as pd

from features_icu import add_engineered_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES

MODEL_PATH = "models/icu_final_model.joblib"
THRESHOLD_PATH = "models/icu_final_threshold.txt"

GENDERS = ["Female", "Male"]

# Reasonable clinical bounds for validation - loosely based on the range seen in
# the training data, widened a bit to allow for genuinely sicker patients than
# the (small, synthetic) training set happened to include.
VALID_RANGES = {
    "age": (0, 120),
    "heart_rate_bpm": (20, 250),
    "systolic_bp_mmhg": (40, 260),
    "respiratory_rate_bpm": (4, 60),
    "temperature_c": (30.0, 43.0),
    "spo2_percent": (50.0, 100.0),
    "wbc_10e9_l": (0.0, 50.0),
    "lactate_mmol_l": (0.0, 20.0),
    "creatinine_mg_dl": (0.0, 15.0),
    "platelets_10e9_l": (0.0, 800.0),
    "gcs_score": (3, 15),
    "urine_output_ml_kg_hr": (0.0, 5.0),
}


def load_model(model_path: str = MODEL_PATH):
    return joblib.load(model_path)


def load_threshold(threshold_path: str = THRESHOLD_PATH) -> float:
    with open(threshold_path) as f:
        return float(f.read())


def validate_inputs(raw: dict) -> list:
    """Returns a list of human-readable error messages; empty list = valid."""
    errors = []

    if raw.get("gender") not in GENDERS:
        errors.append(f"Gender must be one of: {', '.join(GENDERS)}.")

    for field, (lo, hi) in VALID_RANGES.items():
        value = raw.get(field)
        if value is None or not (lo <= value <= hi):
            errors.append(f"{field.replace('_', ' ').title()} must be between {lo} and {hi}.")

    if raw.get("systolic_bp_mmhg", 1) == 0:
        errors.append("Systolic BP cannot be 0 (used as a denominator for shock index).")

    return errors


def predict_sepsis_risk(model, threshold: float, raw: dict) -> dict:
    """
    Takes a validated dict of raw inputs, applies the same feature engineering
    used in training (shock index), and returns both the raw probability and
    the thresholded risk flag.
    """
    df = pd.DataFrame([raw])
    df = add_engineered_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    probability = float(model.predict_proba(X)[0, 1])
    flagged = probability >= threshold

    return {
        "probability": probability,
        "flagged": flagged,
        "shock_index": float(df["shock_index"].iloc[0]),
    }
