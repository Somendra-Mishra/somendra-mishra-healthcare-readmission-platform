"""Generate the synthetic Meridian General Hospital dataset.

Design goals
------------
* **Seeded and reproducible** — every random draw comes from ``SEED``.
* **Seeded from the provided workbook** — the 300 patients in the faculty
  extract become the first 300 patients of the cohort.
* **Learnable, not deterministic** — readmission is drawn from a calibrated
  logistic model with patient-level random effects and noise.
* **Realistically messy** — missing values, duplicates, mixed date formats,
  impossible labs, currency strings, and post-outcome leakage columns are
  injected on purpose and logged in ``injected_defects.json``.
* **Multi-format** — CSV, Excel, nested JSON, SQLite, and a local HTML page.

No real patient data is used anywhere.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .ingest_external import load_workbook

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _weighted(rng: np.random.Generator, values: list[str], weights: list[float], size: int | None = None):
    probs = np.asarray(weights, dtype=float)
    probs = probs / probs.sum()
    return rng.choice(values, size=size, p=probs)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _fmt(date: pd.Timestamp) -> str:
    return pd.Timestamp(date).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Patients
# ---------------------------------------------------------------------------
def load_seed_patients() -> pd.DataFrame:
    """Load the 300 patients supplied in the faculty workbook."""
    try:
        sheets = load_workbook()
        seed = sheets["Bronze_Patients"].copy()
        seed = seed.rename(
            columns={"patient_name": "patient_name", "age": "age", "city": "city"}
        )
        seed["patient_id"] = seed["patient_id"].astype(str).str.strip()
        seed["patient_name"] = seed["patient_name"].astype(str).str.strip()
        seed["age"] = pd.to_numeric(seed["age"], errors="coerce")
        seed["city"] = seed["city"].astype(str).str.strip().str.title()
        seed = seed.dropna(subset=["patient_id", "age"]).drop_duplicates("patient_id")
        seed = seed[seed["patient_id"] != ""]
        return seed[["patient_id", "patient_name", "age", "city"]].reset_index(drop=True)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[warn] could not load seed patients ({exc}); generating 300 instead")
        rng = np.random.default_rng(config.SEED)
        return pd.DataFrame(
            {
                "patient_id": [f"P{i:05d}" for i in range(1, config.N_PROVIDED_PATIENTS + 1)],
                "patient_name": [f"Patient {i:05d}" for i in range(1, config.N_PROVIDED_PATIENTS + 1)],
                "age": rng.integers(18, 81, config.N_PROVIDED_PATIENTS),
                "city": _weighted(rng, config.CITIES, [1] * len(config.CITIES), config.N_PROVIDED_PATIENTS),
            }
        )


def build_patients(rng: np.random.Generator) -> pd.DataFrame:
    seed = load_seed_patients()
    n_seed = len(seed)

    extra_ids = [
        f"P{i:05d}" for i in range(config.N_PROVIDED_PATIENTS + 1, config.N_PATIENTS + 1)
    ]
    extra = pd.DataFrame(
        {
            "patient_id": extra_ids,
            "patient_name": [f"Patient {i:05d}" for i in range(config.N_PROVIDED_PATIENTS + 1, config.N_PATIENTS + 1)],
            "age": rng.integers(18, 86, len(extra_ids)),
            "city": _weighted(rng, config.CITIES, [1.4, 1.2, 0.9, 0.6, 0.9, 0.7], len(extra_ids)),
        }
    )
    patients = pd.concat([seed, extra], ignore_index=True)
    patients = patients.drop_duplicates("patient_id").reset_index(drop=True)
    n = len(patients)

    patients["gender"] = _weighted(rng, config.GENDERS, [0.50, 0.48, 0.02], n)
    patients["insurance_type"] = _weighted(
        rng, config.INSURANCE_TYPES, [0.45, 0.35, 0.15, 0.05], n
    )
    patients["region"] = patients["city"].map(config.REGIONS).fillna("North")
    patients["bmi"] = np.round(np.clip(rng.normal(27.0, 5.5, n), 15, 48), 1)
    patients["smoker"] = _weighted(rng, config.SMOKER_VALUES, [0.55, 0.20, 0.20, 0.05], n)
    patients["primary_language"] = _weighted(
        rng, config.LANGUAGES, [0.45, 0.30, 0.10, 0.08, 0.07], n
    )
    patients["distance_to_hospital_km"] = np.round(
        np.clip(rng.lognormal(mean=2.1, sigma=0.85, size=n), 0.5, 90), 1
    )
    patients["social_support_score"] = np.clip(
        rng.normal(5.5, 2.2, n).round(), 1, 10
    ).astype(int)
    patients["comorbidity_count"] = np.clip(
        rng.poisson(2.2, n), 0, 9
    ).astype(int)
    patients["lives_alone"] = (patients["social_support_score"] <= 3).astype(int)

    today = pd.Timestamp(config.STUDY_END)
    birth_offsets = (patients["age"] * 365.25 + rng.integers(0, 365, n)).astype(int)
    patients["birth_date"] = [
        _fmt(today - pd.Timedelta(days=int(offset))) for offset in birth_offsets
    ]

    # Hidden patient-level risk effect — used only during generation, then dropped.
    patients["_patient_effect"] = rng.normal(0, 0.45, n)
    return patients


# ---------------------------------------------------------------------------
# Encounters
# ---------------------------------------------------------------------------
def _risk_logit(prior_admissions: int, los: int, icu: int, meds: int, comorbidity: int,
                social: int, distance: float, followup: int, disposition: str,
                admission_type: str, department: str, patient_effect: float) -> float:
    logit = 0.0
    logit += 0.55 * min(prior_admissions, 6)
    logit += 0.06 * (los - 5)
    logit += 0.22 * icu
    logit += 0.05 * (meds - 8)
    logit += 0.30 * (comorbidity - 2)
    logit -= 0.12 * (social - 5)
    logit += 0.30 * (distance > 20)
    logit -= 0.50 * followup
    logit += 0.35 * (disposition in {"Rehab", "Nursing facility"})
    logit += 0.30 * (admission_type == "Emergency")
    logit += 2.0 * config.DEPARTMENT_RISK.get(department, 0.1)
    logit += patient_effect
    return logit


def _calibrate_intercept(logits: np.ndarray, target: float) -> float:
    lo, hi = -12.0, 4.0
    for _ in range(80):
        mid = (lo + hi) / 2
        rate = float(_sigmoid(logits + mid).mean())
        if rate > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def build_encounters(patients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    # itertuples renames underscore-prefixed columns, so expose the hidden
    # patient effect under a normal name for the loop.
    patients = patients.rename(columns={"_patient_effect": "patient_effect"})
    start = pd.Timestamp(config.STUDY_START)
    end = pd.Timestamp(config.STUDY_END)
    span_days = (end - start).days
    rows: list[dict[str, Any]] = []
    counter = 0

    # --- Base (index) encounters -----------------------------------------
    for patient in patients.itertuples(index=False):
        n = int(rng.integers(config.ENCOUNTERS_PER_PATIENT[0], config.ENCOUNTERS_PER_PATIENT[1] + 1))
        offsets = np.sort(rng.integers(0, span_days, n))
        prior_dates: list[pd.Timestamp] = []
        prior_los: list[int] = []

        for offset in offsets:
            admission = start + pd.Timedelta(days=int(offset))
            department = str(_weighted(rng, config.DEPARTMENTS, [1.3, 1.0, 1.1, 1.5, 0.9, 0.7]))
            admission_type = str(_weighted(rng, config.ADMISSION_TYPES, [0.45, 0.35, 0.20]))
            los = int(np.clip(round(rng.lognormal(mean=1.55, sigma=0.55)), 1, 30))
            discharge = admission + pd.Timedelta(days=los)
            icu = int(rng.integers(0, min(3, los) + 1)) if los > 3 and rng.random() < 0.28 else 0
            procedures = int(rng.integers(0, 7))
            meds = int(np.clip(rng.normal(9, 3.5), 1, 25).round())
            disposition = str(_weighted(rng, config.DISPOSITIONS, [0.62, 0.15, 0.12, 0.11]))
            followup = int(rng.random() < 0.70)
            days_to_followup = int(rng.integers(3, 31)) if followup else np.nan

            window_start = admission - pd.Timedelta(days=365)
            prior_admissions = sum(1 for d in prior_dates if window_start <= d < admission)
            prior_mean_los = float(np.mean(prior_los)) if prior_los else 0.0
            days_since_last = (
                (admission - prior_dates[-1]).days if prior_dates else 999
            )

            logit = _risk_logit(
                prior_admissions, los, icu, meds, patient.comorbidity_count,
                patient.social_support_score, patient.distance_to_hospital_km,
                followup, disposition, admission_type, department,
                patient.patient_effect,
            )
            counter += 1
            rows.append(
                {
                    "encounter_id": f"ENC{counter:06d}",
                    "patient_id": patient.patient_id,
                    "admission_date": _fmt(admission),
                    "discharge_date": _fmt(discharge),
                    "department": department,
                    "admission_type": admission_type,
                    "length_of_stay_days": los,
                    "icu_days": icu,
                    "num_procedures": procedures,
                    "num_medications": meds,
                    "discharge_disposition": disposition,
                    "followup_scheduled": followup,
                    "days_to_followup": days_to_followup,
                    "prior_admissions_12m": prior_admissions,
                    "prior_mean_los": round(prior_mean_los, 2),
                    "days_since_last_discharge": days_since_last,
                    "is_readmission": 0,
                    "parent_encounter_id": "",
                    "readmitted_30d": 0,  # filled after calibration
                    "readmission_date": "",
                    "_logit": logit,
                }
            )
            prior_dates.append(discharge)
            prior_los.append(los)

    base = pd.DataFrame(rows)

    # --- Calibrate and draw the outcome ----------------------------------
    intercept = _calibrate_intercept(base["_logit"].to_numpy(), config.TARGET_READMISSION_RATE)
    probs = _sigmoid(base["_logit"].to_numpy() + intercept)
    base["_risk_probability"] = probs
    base["readmitted_30d"] = (rng.random(len(base)) < probs).astype(int)

    # --- Append the readmission encounters -------------------------------
    readmission_rows: list[dict[str, Any]] = []
    for row in base.itertuples(index=False):
        if row.readmitted_30d != 1:
            continue
        discharge = pd.Timestamp(row.discharge_date)
        readmit = discharge + pd.Timedelta(days=int(rng.integers(1, 31)))
        los = int(np.clip(round(rng.lognormal(mean=1.3, sigma=0.5)), 1, 12))
        readmit_discharge = readmit + pd.Timedelta(days=los)
        counter += 1
        readmission_rows.append(
            {
                "encounter_id": f"ENC{counter:06d}",
                "patient_id": row.patient_id,
                "admission_date": _fmt(readmit),
                "discharge_date": _fmt(readmit_discharge),
                "department": row.department,
                "admission_type": "Emergency",
                "length_of_stay_days": los,
                "icu_days": int(rng.integers(0, 2)),
                "num_procedures": int(rng.integers(0, 4)),
                "num_medications": int(np.clip(rng.normal(10, 3), 1, 25).round()),
                "discharge_disposition": str(_weighted(rng, config.DISPOSITIONS, [0.55, 0.18, 0.15, 0.12])),
                "followup_scheduled": int(rng.random() < 0.8),
                "days_to_followup": int(rng.integers(3, 21)),
                "prior_admissions_12m": int(row.prior_admissions_12m) + 1,
                "prior_mean_los": float(row.prior_mean_los),
                "days_since_last_discharge": (readmit - discharge).days,
                "is_readmission": 1,
                "parent_encounter_id": row.encounter_id,
                "readmitted_30d": np.nan,
                "readmission_date": _fmt(readmit),
                "_logit": np.nan,
                "_risk_probability": np.nan,
            }
        )
        base.loc[base["encounter_id"] == row.encounter_id, "readmission_date"] = _fmt(readmit)

    encounters = pd.concat([base, pd.DataFrame(readmission_rows)], ignore_index=True)
    encounters = encounters.sort_values(["patient_id", "admission_date"]).reset_index(drop=True)

    # Post-outcome leakage columns (only known after the readmission event).
    readmit_flag = encounters["readmitted_30d"].fillna(0).astype(int)
    diagnoses = _weighted(
        rng,
        ["Heart failure", "Pneumonia", "Sepsis", "COPD exacerbation", "AKI"],
        [0.28, 0.25, 0.18, 0.17, 0.12],
        len(encounters),
    )
    encounters["readmission_diagnosis"] = pd.Series(diagnoses, index=encounters.index).where(
        readmit_flag == 1, other=None
    )
    encounters["post_discharge_call_completed"] = np.where(
        readmit_flag == 1,
        (rng.random(len(encounters)) < 0.80).astype(int),
        (rng.random(len(encounters)) < 0.50).astype(int),
    )
    encounters["case_manager_assigned_after_readmission"] = np.where(
        readmit_flag == 1, (rng.random(len(encounters)) < 0.70).astype(int), 0
    )
    return encounters.drop(columns=["_logit", "_risk_probability"])


# ---------------------------------------------------------------------------
# Labs
# ---------------------------------------------------------------------------
def build_labs(encounters: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    counter = 0
    for enc in encounters.itertuples(index=False):
        n_tests = int(rng.integers(3, 7))
        tests = rng.choice(list(config.LAB_TESTS), size=n_tests, replace=False)
        admission = pd.Timestamp(enc.admission_date)
        los = max(int(enc.length_of_stay_days), 1)
        for test in tests:
            spec = config.LAB_TESTS[str(test)]
            value = float(rng.normal(spec["mean"], spec["sd"]))
            if rng.random() < 0.18:  # deliberately abnormal
                value = value * rng.uniform(1.4, 2.2) if rng.random() < 0.5 else value * rng.uniform(0.45, 0.7)
            counter += 1
            rows.append(
                {
                    "lab_id": f"LAB{counter:07d}",
                    "encounter_id": enc.encounter_id,
                    "test_date": _fmt(admission + pd.Timedelta(days=int(rng.integers(0, los + 1)))),
                    "test_name": str(test),
                    "value": round(value, 2),
                    "unit": spec["unit"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Clinical notes
# ---------------------------------------------------------------------------
def build_notes(encounters: pd.DataFrame, patients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    patient_map = patients.set_index("patient_id")
    rows: list[dict[str, Any]] = []
    counter = 0
    for enc in encounters.itertuples(index=False):
        if rng.random() > 0.35:
            continue
        patient = patient_map.loc[enc.patient_id]
        sentences: list[str] = ["Patient stable at discharge; vitals within normal limits."]
        if patient["social_support_score"] <= 3:
            sentences.append("Patient lives alone and reports limited family support at home.")
        if patient["comorbidity_count"] >= 4:
            sentences.append("Multiple comorbidities noted; medication reconciliation completed before discharge.")
        if int(enc.num_medications) >= 10:
            sentences.append("Polypharmacy review completed; high-risk medication list provided to patient.")
        if int(enc.followup_scheduled) == 1:
            sentences.append(f"Follow-up appointment scheduled within {int(enc.days_to_followup)} days.")
        readmitted = 0 if pd.isna(enc.readmitted_30d) else int(enc.readmitted_30d)
        # Symptom language must not depend on the outcome, or the derived text
        # flags would leak the target. It depends on clinical burden instead.
        symptom_p = (
            0.08
            + 0.05 * (patient["comorbidity_count"] >= 3)
            + 0.05 * (patient["social_support_score"] <= 4)
        )
        if rng.random() < symptom_p:
            sentences.append(
                "Patient reported worsening shortness of breath and medication non-compliance."
            )
        if enc.discharge_disposition in {"Rehab", "Nursing facility"}:
            sentences.append("Discharged to a rehabilitation facility for ongoing monitoring.")
        if rng.random() < 0.3:
            sentences.append("Patient counselled on diet, smoking cessation, and warning signs.")
        take = int(rng.integers(1, len(sentences) + 1))
        text = " ".join(rng.permutation(sentences)[:take])
        counter += 1
        rows.append(
            {
                "note_id": f"NOTE{counter:05d}",
                "encounter_id": enc.encounter_id,
                "note_date": enc.discharge_date,
                "note_type": str(_weighted(rng, ["Discharge", "Progress", "Nursing"], [0.6, 0.25, 0.15])),
                "note_text": text,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Monthly operations
# ---------------------------------------------------------------------------
def build_monthly_ops(rng: np.random.Generator) -> pd.DataFrame:
    months = pd.date_range("2023-07-01", periods=36, freq="MS")
    rows = []
    for i, month in enumerate(months):
        seasonal = 1.0 + 0.18 * np.cos(2 * np.pi * (month.month - 1) / 12)  # winter peak
        trend = 1.0 + 0.006 * i
        admissions = int(np.clip(380 * trend * seasonal + rng.normal(0, 22), 250, 620))
        readmission_rate = np.clip(0.125 + 0.012 * np.cos(2 * np.pi * (month.month - 1) / 12) + rng.normal(0, 0.008), 0.08, 0.20)
        readmissions = int(round(admissions * readmission_rate))
        rows.append(
            {
                "month": month.strftime("%Y-%m"),
                "admissions": admissions,
                "readmissions": readmissions,
                "readmission_rate_pct": round(100 * readmissions / admissions, 2),
                "bed_occupancy_pct": round(float(np.clip(72 * trend * seasonal + rng.normal(0, 3), 55, 98)), 1),
                "avg_length_of_stay": round(float(np.clip(4.6 + rng.normal(0, 0.35), 3.2, 6.5)), 2),
                "staffing_ratio": round(float(np.clip(1.8 + 0.01 * i + rng.normal(0, 0.06), 1.5, 2.3)), 2),
                "ed_wait_minutes": round(float(np.clip(48 * seasonal + rng.normal(0, 6), 25, 95)), 1),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Defect injection
# ---------------------------------------------------------------------------
def inject_defects(
    patients: pd.DataFrame,
    encounters: pd.DataFrame,
    labs: pd.DataFrame,
    notes: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    defects: list[dict[str, Any]] = []
    patients = patients.copy()
    encounters = encounters.copy()
    labs = labs.copy()
    notes = notes.copy()

    def log(table: str, column: str, count: int, description: str) -> None:
        defects.append({"table": table, "column": column, "rows_affected": int(count), "description": description})

    # --- Patients --------------------------------------------------------
    n = len(patients)
    idx = rng.choice(n, size=int(n * 0.06), replace=False)
    patients.loc[idx, "bmi"] = np.nan
    log("patients", "bmi", len(idx), "Missing BMI (6%)")

    idx = rng.choice(n, size=int(n * 0.01), replace=False)
    patients["bmi"] = patients["bmi"].astype(object)
    patients.loc[idx, "bmi"] = "N/A"
    log("patients", "bmi", len(idx), "BMI stored as text 'N/A' (1%)")

    idx = rng.choice(n, size=int(n * 0.10), replace=False)
    patients.loc[idx, "social_support_score"] = np.nan
    log("patients", "social_support_score", len(idx), "Missing social support score (10%)")

    idx = rng.choice(n, size=int(n * 0.08), replace=False)
    variants = rng.choice(["M", "male", " Male", "F", "female"], size=len(idx))
    patients.loc[idx, "gender"] = variants
    log("patients", "gender", len(idx), "Gender casing/abbreviation variants (8%)")

    idx = rng.choice(n, size=int(n * 0.05), replace=False)
    patients.loc[idx, "city"] = patients.loc[idx, "city"].str.upper()
    log("patients", "city", len(idx), "City in upper case (5%)")

    idx = rng.choice(n, size=3, replace=False)
    patients.loc[idx, "distance_to_hospital_km"] = 9999
    log("patients", "distance_to_hospital_km", len(idx), "Impossible distance 9999 km (3 rows)")

    idx = rng.choice(n, size=5, replace=False)
    patients.loc[idx, "birth_date"] = "2030-01-01"
    log("patients", "birth_date", len(idx), "Future birth date (5 rows)")

    dup = patients.sample(frac=0.02, random_state=config.SEED)
    patients = pd.concat([patients, dup], ignore_index=True)
    log("patients", "all", len(dup), "Duplicate patient rows (2%)")

    # --- Encounters ------------------------------------------------------
    n = len(encounters)
    idx = rng.choice(n, size=int(n * 0.03), replace=False)
    encounters.loc[idx, "discharge_disposition"] = np.nan
    log("encounters", "discharge_disposition", len(idx), "Missing discharge disposition (3%)")

    idx = rng.choice(n, size=int(n * 0.01), replace=False)
    encounters.loc[idx, "length_of_stay_days"] = rng.choice([0, -2], size=len(idx))
    log("encounters", "length_of_stay_days", len(idx), "Zero/negative length of stay (1%)")

    idx = rng.choice(n, size=int(n * 0.01), replace=False)
    for i in idx:
        encounters.loc[i, ["admission_date", "discharge_date"]] = [
            encounters.loc[i, "discharge_date"],
            encounters.loc[i, "admission_date"],
        ]
    log("encounters", "admission_date", len(idx), "Discharge date before admission date (1%)")

    idx = rng.choice(n, size=int(n * 0.10), replace=False)
    encounters.loc[idx, "admission_date"] = encounters.loc[idx, "admission_date"].map(
        lambda d: pd.Timestamp(d).strftime("%d/%m/%Y")
    )
    log("encounters", "admission_date", len(idx), "Mixed date format DD/MM/YYYY (10%)")

    idx = rng.choice(n, size=int(n * 0.05), replace=False)
    encounters.loc[idx, "department"] = encounters.loc[idx, "department"].str.upper()
    log("encounters", "department", len(idx), "Department in upper case (5%)")

    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    encounters.loc[idx, "days_to_followup"] = 90
    log("encounters", "days_to_followup", len(idx), "Follow-up delay of 90 days (2%)")

    # --- Labs ------------------------------------------------------------
    n = len(labs)
    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    impossible = {
        "Creatinine": 99.0,
        "Glucose": -5.0,
        "Hemoglobin": 0.0,
        "Sodium": 400.0,
        "HbA1c": 45.0,
        "Potassium": 20.0,
    }
    for i in idx:
        labs.loc[i, "value"] = impossible.get(labs.loc[i, "test_name"], 999.0)
    log("labs", "value", len(idx), "Impossible lab values (2%)")

    idx = rng.choice(n, size=int(n * 0.05), replace=False)
    labs.loc[idx, "unit"] = labs.loc[idx, "unit"].str.upper()
    log("labs", "unit", len(idx), "Inconsistent unit casing (5%)")

    # --- Notes -----------------------------------------------------------
    n = len(notes)
    idx = rng.choice(n, size=int(n * 0.02), replace=False)
    notes.loc[idx, "note_text"] = ""
    log("notes", "note_text", len(idx), "Empty clinical note (2%)")

    dup = notes.sample(frac=0.01, random_state=config.SEED)
    notes = pd.concat([notes, dup], ignore_index=True)
    log("notes", "all", len(dup), "Duplicate note rows (1%)")

    return patients, encounters, labs, notes, defects


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
DATA_DICTIONARY: list[tuple[str, str, str]] = [
    ("patient_id", "string", "Unique patient identifier (P00001...)."),
    ("patient_name", "string", "Synthetic display name."),
    ("age", "integer", "Age in years at the study end date."),
    ("birth_date", "date", "Date of birth (some deliberately invalid)."),
    ("gender", "category", "Female / Male / Other (raw file has variants)."),
    ("city", "category", "Delhi, Gurugram, Faridabad, Rewari, Noida, Ghaziabad."),
    ("region", "category", "Derived from city."),
    ("insurance_type", "category", "Private / Public / Self-pay / Charity."),
    ("bmi", "float", "Body-mass index (raw file has missing and 'N/A')."),
    ("smoker", "category", "Never / Former / Current / Unknown."),
    ("primary_language", "category", "Preferred language."),
    ("distance_to_hospital_km", "float", "Home-to-hospital distance."),
    ("social_support_score", "integer", "1 (low) to 10 (high)."),
    ("comorbidity_count", "integer", "Number of documented comorbidities."),
    ("lives_alone", "binary", "Derived from low social support."),
    ("encounter_id", "string", "Unique inpatient encounter identifier."),
    ("admission_date", "date", "Admission date (raw file mixes formats)."),
    ("discharge_date", "date", "Discharge date."),
    ("department", "category", "Clinical department."),
    ("admission_type", "category", "Emergency / Elective / Urgent."),
    ("length_of_stay_days", "integer", "Days from admission to discharge."),
    ("icu_days", "integer", "Days spent in intensive care."),
    ("num_procedures", "integer", "Procedures performed during the encounter."),
    ("num_medications", "integer", "Distinct medications on the discharge list."),
    ("discharge_disposition", "category", "Home / Rehab / Nursing facility / Home with home care."),
    ("followup_scheduled", "binary", "Whether a follow-up appointment was booked."),
    ("days_to_followup", "integer", "Days until the booked follow-up."),
    ("prior_admissions_12m", "integer", "Admissions in the 365 days before this one (leakage-safe)."),
    ("prior_mean_los", "float", "Mean length of stay of prior admissions."),
    ("days_since_last_discharge", "integer", "Days since the previous discharge (999 if none)."),
    ("is_readmission", "binary", "1 if this encounter is itself a readmission."),
    ("parent_encounter_id", "string", "Index encounter that this readmission followed."),
    ("readmitted_30d", "binary", "TARGET: unplanned readmission within 30 days."),
    ("readmission_diagnosis", "string", "LEAKAGE: only known after the outcome."),
    ("post_discharge_call_completed", "binary", "LEAKAGE: only known after the outcome."),
    ("case_manager_assigned_after_readmission", "binary", "LEAKAGE: only known after the outcome."),
    ("test_name", "category", "HbA1c, Creatinine, Sodium, Hemoglobin, Glucose, Potassium."),
    ("value", "float", "Laboratory result."),
    ("unit", "string", "Measurement unit (raw file has casing variants)."),
    ("note_text", "text", "Synthetic clinical note text."),
]


def _write_excel(patients: pd.DataFrame, path: Path) -> None:
    dictionary = pd.DataFrame(DATA_DICTIONARY, columns=["column", "type", "description"])
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        patients.to_excel(writer, sheet_name="patients_raw", index=False)
        dictionary.to_excel(writer, sheet_name="data_dictionary", index=False)


def _to_float(value: Any) -> float | None:
    """Coerce to float, returning None for NaN/text placeholders."""
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _write_nested_json(patients: pd.DataFrame, path: Path) -> None:
    records = []
    for row in patients.head(600).itertuples(index=False):
        records.append(
            {
                "patient_id": row.patient_id,
                "patient_name": row.patient_name,
                "age": _to_int(row.age),
                "gender": row.gender,
                "address": {
                    "city": row.city,
                    "region": row.region,
                    "distance_km": _to_float(row.distance_to_hospital_km),
                },
                "insurance": {
                    "type": row.insurance_type,
                    "primary_language": row.primary_language,
                },
                "clinical": {
                    "bmi": _to_float(row.bmi),
                    "smoker": row.smoker,
                    "comorbidity_count": _to_int(row.comorbidity_count),
                    "social_support_score": _to_int(row.social_support_score),
                },
                "emergency_contact": {
                    "name": f"Contact {row.patient_id[-5:]}",
                    "phone": f"+91-9{int(row.patient_id[-5:]) % 100000000:08d}",
                },
            }
        )
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _write_sqlite(
    patients: pd.DataFrame,
    encounters: pd.DataFrame,
    labs: pd.DataFrame,
    notes: pd.DataFrame,
    monthly: pd.DataFrame,
    path: Path,
) -> None:
    with sqlite3.connect(path) as conn:
        patients.drop(columns=[c for c in patients.columns if c.startswith("_")]).to_sql(
            "patients", conn, if_exists="replace", index=False
        )
        encounters.to_sql("encounters", conn, if_exists="replace", index=False)
        labs.to_sql("labs", conn, if_exists="replace", index=False)
        notes.to_sql("clinical_notes", conn, if_exists="replace", index=False)
        monthly.to_sql("monthly_operations", conn, if_exists="replace", index=False)


def _write_html(path: Path) -> None:
    rows = [
        ("Cardiology", "42", "03", "Mon-Sat 09:00-17:00"),
        ("Oncology", "36", "05", "Mon-Fri 08:00-16:00"),
        ("Orthopedics", "48", "02", "Mon-Sat 09:00-18:00"),
        ("General Medicine", "60", "01", "Daily 08:00-20:00"),
        ("Pulmonology", "30", "04", "Mon-Sat 09:00-17:00"),
        ("Neurology", "24", "06", "Mon-Fri 10:00-16:00"),
    ]
    body = "\n".join(
        f"<tr><td>{d}</td><td>{beds}</td><td>{floor}</td><td>{hours}</td></tr>"
        for d, beds, floor, hours in rows
    )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Meridian General Hospital - Department Directory</title></head>
<body>
<h1>Meridian General Hospital</h1>
<p>Synthetic department directory used to demonstrate offline web-data extraction.</p>
<table id="departments">
<thead><tr><th>Department</th><th>Beds</th><th>Floor</th><th>Visiting Hours</th></tr></thead>
<tbody>
{body}
</tbody></table>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def _write_data_dictionary(path: Path) -> None:
    lines = ["# Data Dictionary — Meridian General Hospital (synthetic)", "",
             "All data is synthetic and generated by `src/generate_data.py` with `SEED=42`.", "",
             "| Column | Type | Description |", "|---|---|---|"]
    for column, dtype, description in DATA_DICTIONARY:
        lines.append(f"| `{column}` | {dtype} | {description} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_all(
    patients: pd.DataFrame,
    encounters: pd.DataFrame,
    labs: pd.DataFrame,
    notes: pd.DataFrame,
    monthly: pd.DataFrame,
    defects: list[dict[str, Any]],
) -> dict[str, Any]:
    config.ensure_dirs()
    # Drop generation-only helper columns before writing anything.
    patients_out = patients.drop(
        columns=[c for c in patients.columns if c.startswith("_") or c == "patient_effect"]
    )

    patients_out.to_csv(config.RAW_DIR / "patients.csv", index=False)
    encounters.to_csv(config.RAW_DIR / "encounters.csv", index=False)
    labs.to_csv(config.RAW_DIR / "labs.csv", index=False)
    notes.to_csv(config.RAW_DIR / "clinical_notes.csv", index=False)
    monthly.to_csv(config.RAW_DIR / "monthly_operations.csv", index=False)

    _write_excel(patients_out, config.RAW_DIR / "patients.xlsx")
    _write_nested_json(patients_out, config.RAW_DIR / "patients_nested.json")
    _write_sqlite(patients_out, encounters, labs, notes, monthly, config.RAW_DIR / "meridian.db")
    _write_html(config.RAW_DIR / "hospital_directory.html")
    _write_data_dictionary(config.DATA_DICTIONARY)

    metadata = {
        "dataset": "Meridian General Hospital synthetic inpatient EHR",
        "version": "v1_raw",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": config.SEED,
        "synthetic": True,
        "real_data_used": False,
        "source_workbook": config.EXTERNAL_WORKBOOK.name,
        "patients_from_workbook": config.N_PROVIDED_PATIENTS,
        "patients_synthetic": config.N_SYNTHETIC_PATIENTS,
        "rows": {
            "patients": int(len(patients_out)),
            "encounters": int(len(encounters)),
            "labs": int(len(labs)),
            "clinical_notes": int(len(notes)),
            "monthly_operations": int(len(monthly)),
        },
        "target": config.TARGET,
        "readmission_rate": round(float(encounters.loc[encounters["is_readmission"] == 0, "readmitted_30d"].mean()), 4),
        "leakage_columns": config.LEAKAGE_COLUMNS,
        "injected_defects": defects,
        "formats": ["csv", "xlsx", "json", "sqlite", "html"],
    }
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    config.DEFECTS_LOG.write_text(json.dumps(defects, indent=2), encoding="utf-8")
    return metadata


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def generate(seed: int = config.SEED) -> dict[str, Any]:
    config.ensure_dirs()
    rng = np.random.default_rng(seed)
    patients = build_patients(rng)
    encounters = build_encounters(patients, rng)
    labs = build_labs(encounters, rng)
    notes = build_notes(encounters, patients, rng)
    monthly = build_monthly_ops(rng)

    defect_rng = np.random.default_rng(seed + 1)
    patients, encounters, labs, notes, defects = inject_defects(
        patients, encounters, labs, notes, defect_rng
    )
    return export_all(patients, encounters, labs, notes, monthly, defects)


if __name__ == "__main__":
    meta = generate()
    print(json.dumps(meta, indent=2, default=str)[:3000])
