"""Central configuration for the Meridian Readmission Intelligence Platform.

Every path, seed, and domain constant lives here so the whole pipeline is
reproducible from a single place (course Session 11: reproducibility).
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"
RAW_DIR = DATA_DIR / "raw"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
PROCESSED_DIR = DATA_DIR / "processed"
QUARANTINE_DIR = DATA_DIR / "quarantine"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

EXTERNAL_WORKBOOK = EXTERNAL_DIR / "CAPSTONE_DATA_PROJECT_2601060088.xlsx"
METADATA_FILE = RAW_DIR / "metadata.json"
DEFECTS_LOG = RAW_DIR / "injected_defects.json"
DATA_DICTIONARY = DOCS_DIR / "data_dictionary.md"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Cohort sizing
# ---------------------------------------------------------------------------
N_PROVIDED_PATIENTS = 300
N_SYNTHETIC_PATIENTS = 1_200
N_PATIENTS = N_PROVIDED_PATIENTS + N_SYNTHETIC_PATIENTS
ENCOUNTERS_PER_PATIENT = (4, 14)
TARGET_READMISSION_RATE = 0.13

# Study window for the synthetic inpatient EHR.
STUDY_START = "2023-01-01"
STUDY_END = "2026-06-30"

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------
CITIES = ["Delhi", "Gurugram", "Faridabad", "Rewari", "Noida", "Ghaziabad"]
REGIONS = {
    "Delhi": "North",
    "Gurugram": "South",
    "Faridabad": "South",
    "Rewari": "West",
    "Noida": "East",
    "Ghaziabad": "East",
}
GENDERS = ["Female", "Male", "Other"]
INSURANCE_TYPES = ["Private", "Public", "Self-pay", "Charity"]
LANGUAGES = ["Hindi", "English", "Punjabi", "Urdu", "Haryanvi"]
SMOKER_VALUES = ["Never", "Former", "Current", "Unknown"]

DEPARTMENTS = [
    "Cardiology",
    "Oncology",
    "Orthopedics",
    "General Medicine",
    "Pulmonology",
    "Neurology",
]
DEPARTMENT_RISK = {
    "Cardiology": 0.20,
    "Oncology": 0.18,
    "Pulmonology": 0.16,
    "Neurology": 0.12,
    "General Medicine": 0.10,
    "Orthopedics": 0.06,
}
ADMISSION_TYPES = ["Emergency", "Elective", "Urgent"]
DISPOSITIONS = ["Home", "Rehab", "Nursing facility", "Home with home care"]

LAB_TESTS = {
    "HbA1c": {"unit": "%", "low": 4.0, "high": 5.7, "mean": 6.1, "sd": 1.4},
    "Creatinine": {"unit": "mg/dL", "low": 0.6, "high": 1.3, "mean": 1.2, "sd": 0.7},
    "Sodium": {"unit": "mmol/L", "low": 135, "high": 145, "mean": 139, "sd": 4.5},
    "Hemoglobin": {"unit": "g/dL", "low": 12.0, "high": 17.0, "mean": 13.2, "sd": 1.9},
    "Glucose": {"unit": "mg/dL", "low": 70, "high": 140, "mean": 128, "sd": 38},
    "Potassium": {"unit": "mmol/L", "low": 3.5, "high": 5.1, "mean": 4.2, "sd": 0.6},
}

# Columns that would only be known AFTER the outcome and must never be used
# as model features (course Session 21 / 33: data leakage).
LEAKAGE_COLUMNS = [
    "readmission_diagnosis",
    "post_discharge_call_completed",
    "case_manager_assigned_after_readmission",
]

TARGET = "readmitted_30d"
ID_COLUMNS = ["patient_id", "encounter_id", "appointment_id", "bill_id"]

# ---------------------------------------------------------------------------
# Model feature groups
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "comorbidity_count",
    "social_support_score",
    "distance_to_hospital_km",
    "length_of_stay_days",
    "icu_days",
    "num_procedures",
    "num_medications",
    "prior_admissions_12m",
    "prior_mean_los",
    "days_since_last_discharge",
    "abnormal_lab_count",
    "lab_hba1c_mean",
    "lab_creatinine_mean",
    "lab_sodium_mean",
    "lab_hemoglobin_mean",
    "lab_glucose_mean",
    "lab_potassium_mean",
    "admission_month",
    "admission_dayofweek",
]

CATEGORICAL_FEATURES = [
    "gender",
    "city",
    "insurance_type",
    "department",
    "admission_type",
    "discharge_disposition",
    "smoker",
]

BINARY_FEATURES = [
    "is_weekend_admission",
    "followup_scheduled",
    "polypharmacy",
    "prolonged_los",
    "icu_flag",
    "followup_gap_flag",
    "lives_alone_flag",
    "noncompliance_flag",
    "breathlessness_flag",
]

TEXT_FEATURE = "note_text"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ALL_DIRS = [
    DATA_DIR,
    EXTERNAL_DIR,
    RAW_DIR,
    BRONZE_DIR,
    SILVER_DIR,
    GOLD_DIR,
    PROCESSED_DIR,
    QUARANTINE_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    DOCS_DIR,
    DOCS_DIR / "screenshots",
]


def ensure_dirs() -> None:
    """Create every directory the pipeline writes to (idempotent)."""
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Seed         : {SEED}")
    print(f"Patients     : {N_PATIENTS} ({N_PROVIDED_PATIENTS} provided + {N_SYNTHETIC_PATIENTS} synthetic)")
