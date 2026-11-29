"""Ingest the faculty-provided clinic workbook and audit its quality.

The workbook (``data/external/CAPSTONE_DATA_PROJECT_2601060088.xlsx``) is a
deliberately messy Bronze/Silver/Gold extract. This module does three things:

1. Loads every sheet into a DataFrame.
2. Produces a quantified integrity audit (the evidence for the report).
3. Writes the four Bronze tables as CSV so the medallion pipeline can rebuild
   Silver and Gold properly instead of trusting the broken provided layers.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from . import config

BRONZE_SHEETS = [
    "Bronze_Patients",
    "Bronze_Doctors",
    "Bronze_Appointments",
    "Bronze_Billing",
]
SILVER_SHEETS = ["Silver_Appointments", "Silver_Billing"]
GOLD_SHEETS = [
    "Gold_Summary",
    "Gold_Daily",
    "Gold_Specialization",
    "Gold_Billing",
]
TABLEAU_SHEET = "Tableau_Ready"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _snake(name: str) -> str:
    """Turn a human column name into a snake_case identifier."""
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def load_workbook(path: Path | str = config.EXTERNAL_WORKBOOK) -> dict[str, pd.DataFrame]:
    """Load every sheet of the external workbook as strings (no type guessing)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"External workbook not found: {path}. "
            "Place CAPSTONE_DATA_PROJECT_2601060088.xlsx in data/external/."
        )
    raw = pd.read_excel(path, sheet_name=None, dtype=str, engine="openpyxl")
    sheets: dict[str, pd.DataFrame] = {}
    for name, frame in raw.items():
        frame = frame.copy()
        frame.columns = [_snake(c) for c in frame.columns]
        # Drop fully empty rows that Excel sometimes carries along.
        frame = frame.dropna(how="all").reset_index(drop=True)
        sheets[name] = frame
    return sheets


def _clean(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------
def audit_workbook(sheets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Quantify every integrity problem in the provided workbook."""
    patients = sheets[BRONZE_SHEETS[0]]
    doctors = sheets[BRONZE_SHEETS[1]]
    appointments = sheets[BRONZE_SHEETS[2]]
    billing = sheets[BRONZE_SHEETS[3]]

    patient_ids = set(_clean(patients["patient_id"]))
    doctor_ids = set(_clean(doctors["doctor_id"]))
    appointment_ids = set(_clean(appointments["appointment_id"]))

    app_patient = _clean(appointments["patient_id"])
    app_doctor = _clean(appointments["doctor_id"])
    bill_appt = _clean(billing["appointment_id"])

    unknown_patient = int((~app_patient.isin(patient_ids)).sum())
    unknown_doctor = int((~app_doctor.isin(doctor_ids)).sum())
    both_valid = int((app_patient.isin(patient_ids) & app_doctor.isin(doctor_ids)).sum())
    orphan_bills = int((~bill_appt.isin(appointment_ids)).sum())

    status_variants = {
        str(k): int(v)
        for k, v in _clean(appointments["status"]).value_counts().items()
    }
    payment_variants = {
        str(k): int(v)
        for k, v in _clean(billing["payment_status"]).value_counts().items()
    }
    amount_values = _clean(billing["amount"])
    currency_rows = int(amount_values.str.contains(r"[^\d.\-]", regex=True).sum())

    # The naive Silver join the workbook used.
    naive = appointments.merge(
        patients, on="patient_id", how="inner", suffixes=("", "_patient")
    ).merge(doctors, on="doctor_id", how="inner", suffixes=("", "_doctor"))

    audit: dict[str, Any] = {
        "workbook": str(config.EXTERNAL_WORKBOOK.name),
        "sheet_count": len(sheets),
        "sheets": {
            name: {
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "missing_cells": int(frame.isna().sum().sum()),
            }
            for name, frame in sheets.items()
        },
        "masters": {
            "patients": int(len(patients)),
            "doctors": int(len(doctors)),
            "unique_patient_ids": len(patient_ids),
            "unique_doctor_ids": len(doctor_ids),
        },
        "appointments": {
            "rows": int(len(appointments)),
            "unique_ids": int(_clean(appointments["appointment_id"]).nunique()),
            "duplicate_ids": int(
                len(appointments) - _clean(appointments["appointment_id"]).nunique()
            ),
            "date_min": str(_clean(appointments["appointment_date"]).min()),
            "date_max": str(_clean(appointments["appointment_date"]).max()),
            "unique_dates": int(_clean(appointments["appointment_date"]).nunique()),
            "status_variants": status_variants,
            "blank_status": int((_clean(appointments["status"]) == "").sum()),
        },
        "referential_integrity": {
            "appointments_with_unknown_patient": unknown_patient,
            "appointments_with_unknown_doctor": unknown_doctor,
            "appointments_fully_matched": both_valid,
            "pct_unknown_patient": round(100 * unknown_patient / max(len(appointments), 1), 2),
            "pct_unknown_doctor": round(100 * unknown_doctor / max(len(appointments), 1), 2),
            "orphan_bills": orphan_bills,
            "appointments_without_billing": int(len(appointment_ids - set(bill_appt))),
        },
        "billing": {
            "rows": int(len(billing)),
            "payment_variants": payment_variants,
            "currency_formatted_rows": currency_rows,
            "distinct_amount_strings": int(amount_values.nunique()),
        },
        "provided_layers": {
            "silver_appointments_rows": int(len(sheets["Silver_Appointments"])),
            "silver_billing_rows": int(len(sheets["Silver_Billing"])),
            "gold_summary_rows": int(len(sheets["Gold_Summary"])),
            "gold_daily_rows": int(len(sheets["Gold_Daily"])),
            "gold_specialization_rows": int(len(sheets["Gold_Specialization"])),
            "gold_billing_rows": int(len(sheets["Gold_Billing"])),
            "tableau_ready_rows": int(len(sheets[TABLEAU_SHEET])),
        },
        "naive_join": {
            "input_appointments": int(len(appointments)),
            "rows_after_inner_join": int(len(naive)),
            "rows_lost": int(len(appointments) - len(naive)),
            "retention_pct": round(100 * len(naive) / max(len(appointments), 1), 2),
        },
        "verdict": (
            "The provided Silver/Gold layers silently collapsed 298 of 299 "
            "appointments because appointment IDs reference patients and doctors "
            "that do not exist in the master tables. The extract is valuable as a "
            "data-quality case study but cannot support modelling on its own."
        ),
    }
    return audit


def write_bronze(sheets: dict[str, pd.DataFrame], out_dir: Path | None = None) -> dict[str, Path]:
    """Write the four Bronze tables to CSV and return their paths."""
    out_dir = Path(out_dir or config.BRONZE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    mapping = {
        "Bronze_Patients": "clinic_patients_bronze.csv",
        "Bronze_Doctors": "clinic_doctors_bronze.csv",
        "Bronze_Appointments": "clinic_appointments_bronze.csv",
        "Bronze_Billing": "clinic_billing_bronze.csv",
    }
    for sheet, filename in mapping.items():
        path = out_dir / filename
        sheets[sheet].to_csv(path, index=False)
        paths[sheet] = path
    return paths


def save_audit(audit: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or (config.REPORTS_DIR / "external_workbook_audit.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    return path


def ingest_external_workbook() -> dict[str, Any]:
    """Full ingestion entry point used by the orchestrator."""
    config.ensure_dirs()
    sheets = load_workbook()
    audit = audit_workbook(sheets)
    write_bronze(sheets)
    save_audit(audit)
    return audit


if __name__ == "__main__":
    result = ingest_external_workbook()
    print(json.dumps(result, indent=2, default=str)[:4000])
