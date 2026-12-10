"""
Feature engineering and preprocessing for the ED wait-time regression track.

I'm keeping this logic here (rather than copy-pasted across notebooks) so the
exact same transformation is used in feature engineering, model training,
tuning, and the Streamlit app - one source of truth, per the brief's
requirement to separate reusable code from notebook experimentation.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns I decided NOT to use as predictors, and why (see 03_feature_engineering_ed.ipynb
# for the full reasoning):
#   - patient_id: identifier, never a feature (per brief)
#   - visit_date, arrival_time, day_of_week: redundant with season/day_type/arrival_hour
#   - registration_time_minutes: happens before my prediction point, but I'm folding its
#     signal into the model differently - see notebook for the final call
#   - consultation_duration_minutes, total_visit_duration_minutes: LEAKAGE. Both only
#     exist after the wait period is already over; total_visit_duration_minutes is
#     literally registration + triage + wait + consultation added together, so it
#     contains my target inside it.
#   - complaint_missing: a helper column I made during EDA only, not a real feature

LEAKAGE_OR_UNUSED_COLUMNS = [
    'patient_id', 'visit_date', 'arrival_time', 'day_of_week',
    'consultation_duration_minutes', 'total_visit_duration_minutes',
    'complaint_missing',
]

TARGET_COLUMN = 'wait_time_to_provider_minutes'

NUMERIC_FEATURES = [
    'age', 'staff_on_duty', 'patients_in_queue_at_arrival',
    'registration_time_minutes', 'triage_time_minutes',
    'triage_priority', 'queue_to_staff_ratio',
]

CATEGORICAL_FEATURES = [
    'department', 'gender', 'day_type', 'season', 'time_period', 'chief_complaint',
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds row-wise engineered features. Every value here is computed from that
    single row alone (no dataset-wide statistics), so it's safe to apply
    before the train/test split without leaking information across rows.
    """
    df = df.copy()

    # Queue-to-staff ratio: how many patients are waiting per staff member.
    # I add 1 to staff_on_duty in the denominator just to avoid a divide-by-zero
    # in case a row ever has 0 staff on duty.
    df['queue_to_staff_ratio'] = df['patients_in_queue_at_arrival'] / (df['staff_on_duty'] + 1)

    # Time-period bucket from arrival_hour, since my EDA showed the relationship
    # between hour and wait time isn't a straight line.
    def bucket_hour(h):
        if 0 <= h < 6:
            return 'Night'
        elif 6 <= h < 12:
            return 'Morning'
        elif 12 <= h < 18:
            return 'Afternoon'
        else:
            return 'Evening'

    df['time_period'] = df['arrival_hour'].apply(bucket_hour)

    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Builds the ColumnTransformer that handles imputation, scaling, and encoding.
    This is fit on training data only - it must never see the test set before
    the final evaluation.
    """
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        # chief_complaint has real missing values (not engineered ones) -
        # I'm filling them with an explicit 'Unknown' category rather than
        # guessing a complaint, since I found in EDA the missingness looks
        # close to random and doesn't need a more complex strategy.
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, NUMERIC_FEATURES),
        ('cat', categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops identifier/leakage columns and returns the frame ready to be split
    into X (NUMERIC_FEATURES + CATEGORICAL_FEATURES) and y (TARGET_COLUMN).
    Assumes add_engineered_features() has already been applied.
    """
    cols_to_drop = [c for c in LEAKAGE_OR_UNUSED_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)
