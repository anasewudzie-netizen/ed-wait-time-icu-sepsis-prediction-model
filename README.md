# Predictive Healthcare Intelligence: ED Wait-Time & ICU Sepsis Risk

Data Scientist Capstone Project — a reproducible ML workflow for two hospital use cases:
1. ED Regression — predict Emergency Department provider waiting time.
2. ICU Classification — predict ICU sepsis risk.

> Educational project. The ICU dataset is synthetic. Neither model is a validated clinical or operational decision-making tool and neither should be used for real patient-care or staffing decisions.

## Status — complete

- [x] Repo structure created
- [x] `01_data_understanding.ipynb` — structure, missingness, and merge checks for all four source files
- [x] `02_eda_ed.ipynb` / `02_eda_icu.ipynb` — exploratory analysis per track
- [x] `03_feature_engineering_ed.ipynb` / `03_feature_engineering_icu.ipynb` — prediction point, leakage audit, engineered features
- [x] `04_ed_wait_regression.ipynb` — ED baseline models and cross-validation
- [x] `05_sepsis_classification.ipynb` — ICU baseline classifiers and cross-validation
- [x] `06_model_tuning_ed.ipynb` / `06_model_tuning_icu.ipynb` — hyperparameter tuning, imbalance handling, one-time final test evaluation
- [x] `07_model_explainability_ed.ipynb` / `07_model_explainability_icu.ipynb` — SHAP analysis and plain-language translation
- [x] `src/` reusable feature-engineering and inference modules (tested)
- [x] `app/app.py` Streamlit prototype (both models, tested end-to-end)
- [x] `requirements.txt` — pinned versions
- [x] `reports/final_report.pdf`

## Final results

| Track | Final model | Key test-set metrics |
|---|---|---|
| ED Wait-Time | Tuned XGBoost Regressor | MAE 6.82 min · RMSE 8.60 min · R² 0.86 |
| ICU Sepsis Risk | Tuned, class-weighted Decision Tree (threshold 0.50) | Recall 0.70 · Precision 0.33 · F1 0.45 · ROC-AUC 0.68 |

Full reasoning, leakage audits, baseline-vs-tuned comparisons, and explainability for both models are in `reports/final_report.pdf` and the numbered notebooks.

## Repository structure
```
healthcare-predictive-capstone/
├── data/
│   ├── raw/                # original CSVs, untouched
│   └── processed/          # train/test splits saved by the feature-engineering notebooks
├── notebooks/               # numbered pipeline notebooks, one pair per track (ED / ICU)
├── src/
│   ├── features_ed.py      # ED feature engineering + preprocessing pipeline
│   ├── features_icu.py      # ICU feature engineering + preprocessing pipeline
│   ├── inference_ed.py      # ED inference + input validation (used by the Streamlit app)
│   └── inference_icu.py     # ICU inference + input validation (used by the Streamlit app)
├── models/                   # saved final model artifacts + all comparison/result CSVs
├── app/
│   └── app.py                # Streamlit prototype — tabs for both tracks
├── reports/
│   └── final_report.pdf      # full written report
├── images/
├── README.md
└── requirements.txt
```

## Datasets
| File | Rows | Description |
|---|---|---|
| `ED_Waiting_Time_Data.csv` | 6,000 | ED operational data; target `wait_time_to_provider_minutes` |
| `ICU_Sepsis_Patient_Summary.csv` | 180 | ICU outcomes; target `developed_sepsis`, plus `sepsis_onset_hour` |
| `ICU_Sepsis_Patient_Data.csv` | 180 | ICU vitals, labs, treatment indicators (joins to summary on `patient_id`) |
| `ICU_Sepsis_Patient_Data_Dictionary.csv` | 18 | Field definitions for the clinical dataset |

## How to run

**Set up the environment:**
```bash
pip install -r requirements.txt
```

**Run the notebooks** (in the order listed under Status above):
```bash
jupyter notebook notebooks/
```
Each notebook is self-contained and re-runs from the raw data. Running `03_feature_engineering_*.ipynb` regenerates `data/processed/`; running `06_model_tuning_*.ipynb` regenerates the final model files in `models/`.

**Run the Streamlit app** (from the project root, not from inside `app/`):
```bash
streamlit run app/app.py
```
This opens a browser window with two tabs — ED Wait-Time and ICU Sepsis Risk — each loading its own final model from `models/`.

## Key constraints followed throughout
- `patient_id` is never used as a feature.
- Missing values and outliers are never silently dropped — every decision is documented in the feature-engineering notebooks.
- Train/test split happens before preprocessing in both tracks; the test set is touched exactly once, after tuning, for final evaluation.
- `sepsis_onset_hour` and all ICU treatment variables (antibiotics, vasopressors, mechanical ventilation) are excluded as leakage, with the full reasoning documented in `03_feature_engineering_icu.ipynb` and the final report.
- Baseline models were evaluated honestly before tuning — in the ED track, the untuned baseline initially beat every tree-based model, a finding kept and discussed rather than hidden.
- The ICU threshold was chosen by inspecting the full precision/recall/F1 sweep, after an initial automated rule picked an impractical, alarm-heavy value — see `06_model_tuning_icu.ipynb` for that correction.

## Known limitations
- The ICU dataset is small (180 patients) and synthetic — see the data dictionary and `reports/final_report.pdf` for the full limitations discussion, including the unverified "early ICU stay" prediction-point assumption and the general caution against treating feature importance as causation.
- Hyperparameter search budgets in the ED track were constrained by a single-CPU-core development environment; a larger search may yield further improvement.
