"""
Feature engineering and preprocessing for the ICU sepsis-risk classification track.

Same philosophy as features_ed.py: one source of truth for feature engineering
and preprocessing, reused across feature engineering, modeling, tuning,
explainability, and (eventually) the Streamlit app.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns I decided NOT to use as predictors, and why (full reasoning in
# 03_feature_engineering_icu.ipynb):
#   - patient_id: identifier, never a feature (per brief)
#   - los_hours: LEAKAGE. This is the TOTAL ICU length of stay - only fully known
#     once the patient's stay is over, which is after my prediction point and
#     potentially after sepsis already happened.
#   - sepsis_onset_hour: LEAKAGE (the leakage-challenge column named in the brief).
#     Only exists for patients who developed sepsis - it's a timestamp of the
#     outcome itself, not a predictor of it.
#   - antibiotics_administered, vasopressors_administered, mechanical_ventilation:
#     LEAKAGE. These are treatments given IN RESPONSE to suspected/confirmed
#     sepsis, not signals available beforehand.

LEAKAGE_OR_UNUSED_COLUMNS = [
    'patient_id', 'los_hours', 'sepsis_onset_hour',
    'antibiotics_administered', 'vasopressors_administered', 'mechanical_ventilation',
]

TARGET_COLUMN = 'developed_sepsis'

NUMERIC_FEATURES = [
    'age', 'heart_rate_bpm', 'systolic_bp_mmhg', 'respiratory_rate_bpm',
    'temperature_c', 'spo2_percent', 'wbc_10e9_l', 'lactate_mmol_l',
    'creatinine_mg_dl', 'platelets_10e9_l', 'gcs_score', 'urine_output_ml_kg_hr',
    'shock_index',
]

CATEGORICAL_FEATURES = ['gender']


def merge_icu_sources(icu_summary: pd.DataFrame, icu_data: pd.DataFrame) -> pd.DataFrame:
    """
    Joins the two ICU source files on patient_id. icu_data repeats age/gender/
    los_hours (already present in icu_summary), so I drop the duplicates from
    icu_data before merging to avoid _x/_y suffix columns.
    """
    icu_data_clinical = icu_data.drop(columns=['age', 'gender', 'los_hours'])
    return icu_summary.merge(icu_data_clinical, on='patient_id', how='inner')


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds row-wise engineered features - safe to apply before the train/test
    split since each value only uses that row's own data.
    """
    df = df.copy()

    # Shock index (heart rate / systolic BP) is a recognized bedside marker of
    # hemodynamic instability, used in real sepsis/trauma assessment - a value
    # above roughly 0.9-1.0 is generally considered concerning. Both of its
    # inputs are vitals I've already included, so this doesn't introduce any
    # new leakage risk.
    df['shock_index'] = df['heart_rate_bpm'] / df['systolic_bp_mmhg']

    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Builds the ColumnTransformer for imputation, scaling, and encoding.
    Must be fit on training data only.
    """
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, NUMERIC_FEATURES),
        ('cat', categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops identifier/leakage columns. Assumes add_engineered_features() has
    already been applied.
    """
    cols_to_drop = [c for c in LEAKAGE_OR_UNUSED_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)
