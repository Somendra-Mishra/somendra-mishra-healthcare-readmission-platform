"""Cleaning and transformation (course Sessions 6, 9, 12).

Every action is logged so the report can show exactly what was repaired.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

GENDER_MAP = {
    "female": "Female",
    "f": "Female",
    "woman": "Female",
    "male": "Male",
    "m": "Male",
    "man": "Male",
    "other": "Other",
    "non-binary": "Other",
    "nonbinary": "Other",
}

UNIT_MAP = {
    "mg/dl": "mg/dL",
    "mg/dL": "mg/dL",
    "mmol/l": "mmol/L",
    "mmol/L": "mmol/L",
    "g/dl": "g/dL",
    "g/dL": "g/dL",
    "%": "%",
}


class CleaningLog:
    """Collects every cleaning decision with a row count."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def add(self, table: str, action: str, rows: int, detail: str = "") -> None:
        self.entries.append(
            {"table": table, "action": action, "rows_affected": int(rows), "detail": detail}
        )

    def to_dict(self) -> dict[str, Any]:
        return {"entries": self.entries, "total_actions": len(self.entries)}


def _parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)


def _mode_or(series: pd.Series, fallback: Any) -> Any:
    mode = series.mode(dropna=True)
    return mode.iloc[0] if not mode.empty else fallback


def _normalise_category(
    series: pd.Series, allowed: list[str], fallback: str
) -> tuple[pd.Series, int]:
    """Map values onto the canonical list case-insensitively.

    ``.str.title()`` cannot be used here because it corrupts multi-word
    categories (``"Nursing facility"`` -> ``"Nursing Facility"``). This maps by
    lower-cased key so the canonical spelling is preserved exactly.

    Returns the cleaned series and the number of rows that had to be replaced.
    """
    lookup = {value.strip().lower(): value for value in allowed}
    raw = series.fillna("").astype(str).str.strip()
    mapped = raw.str.lower().map(lookup)
    replaced = int(mapped.isna().sum())
    return mapped.fillna(fallback), replaced


# ---------------------------------------------------------------------------
# Patients
# ---------------------------------------------------------------------------
def clean_patients(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)

    df["patient_id"] = df["patient_id"].fillna("").astype(str).str.strip()
    df = df[df["patient_id"] != ""]
    log.add("patients", "drop_blank_ids", n0 - len(df))

    n_before = len(df)
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    log.add("patients", "drop_duplicate_patient_ids", n_before - len(df))

    df["patient_name"] = df["patient_name"].fillna("").astype(str).str.strip()

    # Dates and age --------------------------------------------------------
    df["birth_date"] = _parse_dates(df["birth_date"])
    study_end = pd.Timestamp(config.STUDY_END)
    invalid_birth = df["birth_date"].isna() | (df["birth_date"] > study_end) | (
        df["birth_date"] < pd.Timestamp("1900-01-01")
    )
    log.add("patients", "invalid_birth_dates", int(invalid_birth.sum()))

    age_from_birth = ((study_end - df["birth_date"]).dt.days / 365.25).round()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age"] = age_from_birth.where(~invalid_birth, df["age"])

    invalid_age = df["age"].isna() | ~df["age"].between(18, 110)
    log.add("patients", "invalid_ages", int(invalid_age.sum()))
    df.loc[invalid_age, "age"] = np.nan
    df["age"] = df["age"].fillna(df["age"].median()).round().astype(int)

    # Repair impossible birth dates from the (now trustworthy) age so the
    # column is internally consistent rather than left broken.
    df.loc[invalid_birth, "birth_date"] = study_end - pd.to_timedelta(
        df.loc[invalid_birth, "age"] * 365.25 + 180, unit="D"
    )
    log.add("patients", "birth_dates_repaired_from_age", int(invalid_birth.sum()))

    # Gender ---------------------------------------------------------------
    raw_gender = df["gender"].fillna("").astype(str).str.strip().str.lower()
    df["gender"] = raw_gender.map(GENDER_MAP).fillna("Unknown")
    log.add("patients", "gender_normalised", int((raw_gender != df["gender"].str.lower()).sum()))

    # City -----------------------------------------------------------------
    df["city"] = df["city"].fillna("").astype(str).str.strip().str.title()
    valid_city = df["city"].isin(config.CITIES)
    log.add("patients", "city_normalised_or_unknown", int((~valid_city).sum()))
    df.loc[~valid_city, "city"] = "Unknown"
    df["region"] = df["city"].map(config.REGIONS).fillna("Unknown")

    # Numeric fields -------------------------------------------------------
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    invalid_bmi = df["bmi"].isna() | ~df["bmi"].between(10, 60)
    df["bmi_missing_flag"] = invalid_bmi.astype(int)
    log.add("patients", "bmi_missing_or_impossible", int(invalid_bmi.sum()))
    df.loc[invalid_bmi, "bmi"] = np.nan
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    df["social_support_score"] = pd.to_numeric(df["social_support_score"], errors="coerce")
    invalid_social = df["social_support_score"].isna() | ~df["social_support_score"].between(1, 10)
    df["social_support_missing_flag"] = invalid_social.astype(int)
    log.add("patients", "social_support_missing", int(invalid_social.sum()))
    df.loc[invalid_social, "social_support_score"] = np.nan
    df["social_support_score"] = df["social_support_score"].fillna(
        df["social_support_score"].median()
    ).round().astype(int)

    df["distance_to_hospital_km"] = pd.to_numeric(df["distance_to_hospital_km"], errors="coerce")
    invalid_distance = df["distance_to_hospital_km"].isna() | (
        df["distance_to_hospital_km"] > 100
    )
    log.add("patients", "distance_missing_or_impossible", int(invalid_distance.sum()))
    df.loc[invalid_distance, "distance_to_hospital_km"] = np.nan
    df["distance_to_hospital_km"] = df["distance_to_hospital_km"].fillna(
        df["distance_to_hospital_km"].median()
    )

    df["comorbidity_count"] = pd.to_numeric(df["comorbidity_count"], errors="coerce")
    df["comorbidity_count"] = df["comorbidity_count"].fillna(
        df["comorbidity_count"].median()
    ).clip(0, 10).round().astype(int)

    df["lives_alone"] = (df["social_support_score"] <= 3).astype(int)

    # Categories -----------------------------------------------------------
    for column, allowed, fallback in [
        ("insurance_type", config.INSURANCE_TYPES, "Self-pay"),
        ("smoker", config.SMOKER_VALUES, "Unknown"),
        ("primary_language", config.LANGUAGES, "Hindi"),
    ]:
        df[column], replaced = _normalise_category(df[column], allowed, fallback)
        log.add("patients", f"{column}_normalised", replaced)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Encounters
# ---------------------------------------------------------------------------
def clean_encounters(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)

    for column in ("encounter_id", "patient_id"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    df = df[df["encounter_id"] != ""]
    df = df.drop_duplicates(subset=["encounter_id"], keep="first")
    log.add("encounters", "drop_duplicate_encounter_ids", n0 - len(df))

    df["admission_date"] = _parse_dates(df["admission_date"])
    df["discharge_date"] = _parse_dates(df["discharge_date"])
    bad_dates = df["admission_date"].isna() | df["discharge_date"].isna()
    log.add("encounters", "unparseable_dates", int(bad_dates.sum()))

    # Swap reversed dates where possible.
    reversed_mask = (
        df["admission_date"].notna()
        & df["discharge_date"].notna()
        & (df["discharge_date"] < df["admission_date"])
    )
    log.add("encounters", "reversed_dates_swapped", int(reversed_mask.sum()))
    df.loc[reversed_mask, ["admission_date", "discharge_date"]] = df.loc[
        reversed_mask, ["discharge_date", "admission_date"]
    ].to_numpy()

    computed_los = (df["discharge_date"] - df["admission_date"]).dt.days
    df["length_of_stay_days"] = pd.to_numeric(df["length_of_stay_days"], errors="coerce")
    invalid_los = df["length_of_stay_days"].isna() | ~df["length_of_stay_days"].between(1, 60)
    log.add("encounters", "invalid_length_of_stay", int(invalid_los.sum()))

    usable_computed = computed_los.where(computed_los.between(1, 60))
    df["length_of_stay_days"] = df["length_of_stay_days"].where(~invalid_los, usable_computed)
    df["length_of_stay_days"] = df["length_of_stay_days"].fillna(
        df.groupby("department")["length_of_stay_days"].transform("median")
    )
    df["length_of_stay_days"] = df["length_of_stay_days"].fillna(
        df["length_of_stay_days"].median()
    ).round().astype(int)

    df["icu_days"] = pd.to_numeric(df["icu_days"], errors="coerce").fillna(0)
    df["icu_days"] = np.minimum(df["icu_days"], df["length_of_stay_days"]).astype(int)

    df["num_procedures"] = pd.to_numeric(df["num_procedures"], errors="coerce").fillna(0).astype(int)
    df["num_medications"] = pd.to_numeric(df["num_medications"], errors="coerce").fillna(0).astype(int)

    # Categories -----------------------------------------------------------
    df["department"], bad_department = _normalise_category(
        df["department"], config.DEPARTMENTS, "General Medicine"
    )
    log.add("encounters", "department_normalised", bad_department)

    df["admission_type"], bad_type = _normalise_category(
        df["admission_type"], config.ADMISSION_TYPES, "Emergency"
    )
    log.add("encounters", "admission_type_normalised", bad_type)

    df["discharge_disposition"], bad_disposition = _normalise_category(
        df["discharge_disposition"], config.DISPOSITIONS, "Unknown"
    )
    log.add("encounters", "discharge_disposition_missing", bad_disposition)

    df["followup_scheduled"] = (
        pd.to_numeric(df["followup_scheduled"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    )
    df["days_to_followup"] = pd.to_numeric(df["days_to_followup"], errors="coerce")
    df.loc[df["followup_scheduled"] == 0, "days_to_followup"] = np.nan
    df.loc[df["days_to_followup"] > 60, "days_to_followup"] = np.nan

    df["readmitted_30d"] = pd.to_numeric(df["readmitted_30d"], errors="coerce")
    df["is_readmission"] = (
        pd.to_numeric(df["is_readmission"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    )
    df["parent_encounter_id"] = df["parent_encounter_id"].fillna("").astype(str)

    # Future dates are impossible in a discharge dataset.
    future = df["admission_date"] > pd.Timestamp(config.STUDY_END) + pd.Timedelta(days=1)
    log.add("encounters", "future_admission_dates", int(future.sum()))
    df = df[~future]

    df = df[df["patient_id"] != ""]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Labs
# ---------------------------------------------------------------------------
def clean_labs(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df["lab_id"] = df["lab_id"].fillna("").astype(str).str.strip()
    df = df.drop_duplicates(subset=["lab_id"], keep="first")
    log.add("labs", "drop_duplicate_lab_ids", n0 - len(df))

    df["encounter_id"] = df["encounter_id"].fillna("").astype(str).str.strip()
    df["test_name"], _ = _normalise_category(
        df["test_name"], list(config.LAB_TESTS), "Unknown"
    )
    df["test_date"] = _parse_dates(df["test_date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Drop rows for tests outside the dictionary — they cannot be validated
    # or aggregated into per-test features.
    unknown_test = df["test_name"] == "Unknown"
    log.add("labs", "drop_unknown_test_names", int(unknown_test.sum()))
    df = df[~unknown_test]

    plausible = []
    for test, spec in config.LAB_TESTS.items():
        plausible.append((test, spec["low"] * 0.2, spec["high"] * 5.0))
    bounds = {name: (low, high) for name, low, high in plausible}

    invalid = pd.Series(False, index=df.index)
    for test, (low, high) in bounds.items():
        mask = (df["test_name"] == test) & ~df["value"].between(low, high)
        invalid |= mask
    invalid |= df["value"].isna()
    log.add("labs", "impossible_or_missing_values", int(invalid.sum()))
    df.loc[invalid, "value"] = np.nan

    df["unit"] = (
        df["unit"].fillna("").astype(str).str.strip().replace(UNIT_MAP)
    )
    bad_unit = ~df["unit"].isin(["mg/dL", "mmol/L", "g/dL", "%"])
    log.add("labs", "unit_normalised", int(bad_unit.sum()))
    df.loc[bad_unit, "unit"] = df["test_name"].map(
        {k: v["unit"] for k, v in config.LAB_TESTS.items()}
    ).fillna("Unknown")

    df = df.dropna(subset=["value"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------
def clean_notes(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df["note_id"] = df["note_id"].fillna("").astype(str).str.strip()
    df = df.drop_duplicates(subset=["note_id"], keep="first")
    log.add("notes", "drop_duplicate_note_ids", n0 - len(df))

    df["note_text"] = df["note_text"].fillna("").astype(str).str.strip()
    empty = df["note_text"] == ""
    log.add("notes", "drop_empty_notes", int(empty.sum()))
    df = df[~empty]
    df["note_date"] = _parse_dates(df["note_date"])
    df["note_type"] = df["note_type"].fillna("Discharge").astype(str).str.strip().str.title()
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Monthly operations
# ---------------------------------------------------------------------------
def clean_monthly(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    df["month_date"] = pd.to_datetime(df["month"] + "-01", errors="coerce")
    for column in df.select_dtypes(include="number").columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["month_date"]).sort_values("month_date").reset_index(drop=True)
    log.add("monthly_operations", "parsed_month", len(df))
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_cleaning(raw_dir: Path | None = None, silver_dir: Path | None = None) -> dict[str, Any]:
    config.ensure_dirs()
    raw_dir = Path(raw_dir or config.RAW_DIR)
    silver_dir = Path(silver_dir or config.SILVER_DIR)
    silver_dir.mkdir(parents=True, exist_ok=True)
    log = CleaningLog()

    patients = clean_patients(pd.read_csv(raw_dir / "patients.csv"), log)
    encounters = clean_encounters(pd.read_csv(raw_dir / "encounters.csv"), log)
    labs = clean_labs(pd.read_csv(raw_dir / "labs.csv"), log)
    notes = clean_notes(pd.read_csv(raw_dir / "clinical_notes.csv"), log)
    monthly = clean_monthly(pd.read_csv(raw_dir / "monthly_operations.csv"), log)

    # Cascade: encounters removed above (future dates, blanks) leave orphan
    # children. Remove them explicitly and log the count instead of letting
    # them fail referential validation later.
    valid_encounters = set(encounters["encounter_id"])
    orphan_labs = ~labs["encounter_id"].isin(valid_encounters)
    log.add("labs", "drop_orphaned_encounters", int(orphan_labs.sum()))
    labs = labs[~orphan_labs].reset_index(drop=True)

    orphan_notes = ~notes["encounter_id"].isin(valid_encounters)
    log.add("notes", "drop_orphaned_encounters", int(orphan_notes.sum()))
    notes = notes[~orphan_notes].reset_index(drop=True)

    # Patients with no surviving encounter cannot contribute to modelling.
    valid_patients = set(encounters["patient_id"])
    orphan_patients = ~patients["patient_id"].isin(valid_patients)
    log.add("patients", "drop_patients_without_encounters", int(orphan_patients.sum()))
    patients = patients[~orphan_patients].reset_index(drop=True)

    frames = {
        "patients": patients,
        "encounters": encounters,
        "labs": labs,
        "clinical_notes": notes,
        "monthly_operations": monthly,
    }
    for name, frame in frames.items():
        frame.to_csv(silver_dir / f"ehr_{name}_clean.csv", index=False)

    (config.REPORTS_DIR / "cleaning_log.json").write_text(
        json.dumps(log.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    return {"frames": frames, "log": log.to_dict()}


if __name__ == "__main__":
    result = run_cleaning()
    print(json.dumps(result["log"], indent=2, default=str))
