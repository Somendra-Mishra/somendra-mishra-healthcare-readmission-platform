"""Rebuild the clinic medallion (Bronze -> Silver -> Gold) with quarantine.

The provided workbook's own Silver layer kept only 1 of 298 appointments because
it used an inner join against broken master IDs. This module does it properly:

* every source row is accounted for (kept, repaired, or quarantined);
* unmatched records are written to ``data/quarantine/`` instead of vanishing;
* Gold KPIs are computed from the trustworthy subset only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

STATUS_MAP = {
    "completed": "Completed",
    "complete": "Completed",
    "comp": "Completed",
    "done": "Completed",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
    "cancel": "Cancelled",
    "no-show": "No-show",
    "no show": "No-show",
    "noshow": "No-show",
    "missed": "No-show",
    "": "Unknown",
    "nan": "Unknown",
}

PAYMENT_MAP = {
    "paid": "Paid",
    "pending": "Pending",
    "unpaid": "Pending",
    "due": "Pending",
    "": "Unknown",
    "nan": "Unknown",
}


# ---------------------------------------------------------------------------
# Cleaning primitives
# ---------------------------------------------------------------------------
def parse_amount(value: Any) -> float | None:
    """Parse '₹1,000', ' 750 ', '1200.50' -> float; return NaN on failure."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "n/a"}:
        return np.nan
    text = text.replace("₹", "").replace(",", "").replace(" ", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalise_status(value: Any) -> str:
    key = str(value).strip().lower()
    return STATUS_MAP.get(key, "Unknown")


def normalise_payment(value: Any) -> str:
    key = str(value).strip().lower()
    return PAYMENT_MAP.get(key, "Unknown")


def _title(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.title()


# ---------------------------------------------------------------------------
# Silver
# ---------------------------------------------------------------------------
def build_silver(
    bronze_dir: Path | None = None,
    silver_dir: Path | None = None,
    quarantine_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    bronze_dir = Path(bronze_dir or config.BRONZE_DIR)
    silver_dir = Path(silver_dir or config.SILVER_DIR)
    quarantine_dir = Path(quarantine_dir or config.QUARANTINE_DIR)
    for directory in (silver_dir, quarantine_dir):
        directory.mkdir(parents=True, exist_ok=True)

    patients = pd.read_csv(bronze_dir / "clinic_patients_bronze.csv", dtype=str)
    doctors = pd.read_csv(bronze_dir / "clinic_doctors_bronze.csv", dtype=str)
    appointments = pd.read_csv(bronze_dir / "clinic_appointments_bronze.csv", dtype=str)
    billing = pd.read_csv(bronze_dir / "clinic_billing_bronze.csv", dtype=str)

    # --- Patients ---------------------------------------------------------
    patients = patients.copy()
    patients["patient_id"] = patients["patient_id"].fillna("").str.strip()
    patients["patient_name"] = patients["patient_name"].fillna("").str.strip()
    patients["city"] = _title(patients["city"])
    patients["age"] = pd.to_numeric(patients["age"], errors="coerce")
    patients = patients.drop_duplicates(subset=["patient_id"], keep="first")
    patients = patients[patients["patient_id"] != ""]
    patients["age_valid"] = patients["age"].between(18, 110)

    # --- Doctors ----------------------------------------------------------
    doctors = doctors.copy()
    doctors["doctor_id"] = doctors["doctor_id"].fillna("").str.strip()
    doctors["doctor_name"] = doctors["doctor_name"].fillna("").str.strip()
    doctors["specialization"] = _title(doctors["specialization"])
    doctors = doctors.drop_duplicates(subset=["doctor_id"], keep="first")
    doctors = doctors[doctors["doctor_id"] != ""]

    # --- Appointments -----------------------------------------------------
    appt = appointments.copy()
    for col in ("appointment_id", "patient_id", "doctor_id"):
        appt[col] = appt[col].fillna("").str.strip()
    appt["status_raw"] = appt["status"].fillna("").astype(str)
    appt["status"] = appt["status_raw"].map(normalise_status)
    appt["appointment_date"] = pd.to_datetime(
        appt["appointment_date"], errors="coerce", format="mixed"
    )

    appt = appt.merge(
        patients[["patient_id", "patient_name", "city", "age", "age_valid"]],
        on="patient_id",
        how="left",
        indicator="patient_merge",
    )
    appt["patient_match"] = appt["patient_merge"].eq("both")
    appt = appt.drop(columns=["patient_merge"])

    appt = appt.merge(
        doctors[["doctor_id", "doctor_name", "specialization"]],
        on="doctor_id",
        how="left",
        indicator="doctor_merge",
    )
    appt["doctor_match"] = appt["doctor_merge"].eq("both")
    appt = appt.drop(columns=["doctor_merge"])

    def _flag(row: pd.Series) -> str:
        problems = []
        if not row["patient_match"]:
            problems.append("unknown_patient")
        if not row["doctor_match"]:
            problems.append("unknown_doctor")
        if pd.isna(row["appointment_date"]):
            problems.append("invalid_date")
        if row["status"] == "Unknown":
            problems.append("unknown_status")
        return "|".join(problems) if problems else "clean"

    appt["quality_flag"] = appt.apply(_flag, axis=1)
    appt["is_trustworthy"] = appt["patient_match"] & appt["doctor_match"]

    # --- Billing ----------------------------------------------------------
    bill = billing.copy()
    for col in ("bill_id", "appointment_id"):
        bill[col] = bill[col].fillna("").str.strip()
    bill["amount_raw"] = bill["amount"]
    bill["amount"] = bill["amount"].map(parse_amount)
    bill["payment_status_raw"] = bill["payment_status"]
    bill["payment_status"] = bill["payment_status"].map(normalise_payment)
    bill["amount_parse_ok"] = bill["amount"].notna()

    appt_keys = set(appt["appointment_id"])
    bill["appointment_match"] = bill["appointment_id"].isin(appt_keys)

    def _bill_flag(row: pd.Series) -> str:
        problems = []
        if not row["appointment_match"]:
            problems.append("orphan_appointment")
        if not row["amount_parse_ok"]:
            problems.append("unparseable_amount")
        if row["payment_status"] == "Unknown":
            problems.append("unknown_payment_status")
        return "|".join(problems) if problems else "clean"

    bill["quality_flag"] = bill.apply(_bill_flag, axis=1)

    # --- Quarantine -------------------------------------------------------
    appt_quarantine = appt[~appt["patient_match"]].copy()
    bill_quarantine = bill[~bill["appointment_match"]].copy()

    silver = {
        "patients": patients,
        "doctors": doctors,
        "appointments": appt,
        "billing": bill,
    }
    for name, frame in silver.items():
        frame.to_csv(silver_dir / f"clinic_{name}_silver.csv", index=False)
    appt_quarantine.to_csv(quarantine_dir / "clinic_appointments_quarantine.csv", index=False)
    bill_quarantine.to_csv(quarantine_dir / "clinic_billing_quarantine.csv", index=False)

    summary = {
        "appointments_in": int(len(appt)),
        "appointments_trustworthy": int(appt["is_trustworthy"].sum()),
        "appointments_quarantined": int(len(appt_quarantine)),
        "appointments_repairable_partial": int(
            ((~appt["is_trustworthy"]) & appt["patient_match"]).sum()
        ),
        "bills_in": int(len(bill)),
        "bills_orphaned": int(len(bill_quarantine)),
        "amount_rows_repaired": int(bill["amount_raw"].astype(str).str.contains(r"[₹,]", regex=True).sum()),
        "status_rows_normalised": int(
            (appt["status_raw"].str.strip() != appt["status"]).sum()
        ),
        "payment_rows_normalised": int(
            (bill["payment_status_raw"].astype(str).str.strip().str.title() != bill["payment_status"]).sum()
        ),
    }
    (quarantine_dir / "quarantine_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return silver


# ---------------------------------------------------------------------------
# Gold
# ---------------------------------------------------------------------------
def build_gold(
    silver: dict[str, pd.DataFrame] | None = None,
    silver_dir: Path | None = None,
    gold_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    silver_dir = Path(silver_dir or config.SILVER_DIR)
    gold_dir = Path(gold_dir or config.GOLD_DIR)
    gold_dir.mkdir(parents=True, exist_ok=True)

    if silver is None:
        silver = {
            name: pd.read_csv(silver_dir / f"clinic_{name}_silver.csv")
            for name in ("patients", "doctors", "appointments", "billing")
        }

    appt = silver["appointments"]
    bill = silver["billing"]

    # Gold is computed only on trustworthy rows (patient AND doctor matched).
    trusted = appt[appt["is_trustworthy"]].copy()

    total = len(trusted)
    completed = int((trusted["status"] == "Completed").sum())
    cancelled = int((trusted["status"] == "Cancelled").sum())
    no_shows = int((trusted["status"] == "No-show").sum())

    summary = pd.DataFrame(
        [
            {
                "total_appointments": total,
                "completed": completed,
                "cancelled": cancelled,
                "no_shows": no_shows,
                "completion_rate_pct": round(100 * completed / total, 2) if total else 0.0,
            }
        ]
    )

    trusted["appointment_date"] = pd.to_datetime(trusted["appointment_date"], errors="coerce")
    daily = (
        trusted.dropna(subset=["appointment_date"])
        .assign(appointment_date=lambda d: d["appointment_date"].dt.date)
        .groupby("appointment_date", as_index=False)
        .agg(
            appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
        )
        .sort_values("appointment_date")
    )

    specialization = (
        trusted.groupby("specialization", as_index=False)
        .agg(
            appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
        )
        .sort_values("appointments", ascending=False)
    )

    trusted_bills = bill[bill["appointment_match"]].copy()
    billing_gold = (
        trusted_bills.groupby("payment_status", as_index=False)
        .agg(bills=("bill_id", "count"), amount=("amount", "sum"))
        .sort_values("amount", ascending=False)
    )

    quality = (
        appt["quality_flag"]
        .value_counts()
        .rename_axis("quality_flag")
        .reset_index(name="appointments")
    )

    gold = {
        "summary": summary,
        "daily": daily,
        "specialization": specialization,
        "billing": billing_gold,
        "data_quality": quality,
    }
    for name, frame in gold.items():
        frame.to_csv(gold_dir / f"clinic_{name}_gold.csv", index=False)
    return gold


def compare_with_provided_gold(
    gold: dict[str, pd.DataFrame],
    sheets: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Show the difference between our repaired Gold and the workbook's Gold."""
    if sheets is None:
        from .ingest_external import load_workbook

        sheets = load_workbook()
    provided = sheets["Gold_Summary"].iloc[0].to_dict()
    ours = gold["summary"].iloc[0].to_dict()
    comparison = {
        "provided_gold_summary": {k: str(v) for k, v in provided.items()},
        "rebuilt_gold_summary": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in ours.items()},
        "note": (
            "The provided Gold summary describes 1 appointment because the naive "
            "inner join dropped 298 rows. The rebuilt Gold reports only fully "
            "matched rows and separately accounts for every quarantined row."
        ),
    }
    (config.REPORTS_DIR / "gold_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=str), encoding="utf-8"
    )
    return comparison


def run_medallion() -> dict[str, Any]:
    config.ensure_dirs()
    silver = build_silver()
    gold = build_gold(silver)
    comparison = compare_with_provided_gold(gold)
    return {
        "silver_rows": {k: int(len(v)) for k, v in silver.items()},
        "gold_rows": {k: int(len(v)) for k, v in gold.items()},
        "comparison": comparison,
    }


if __name__ == "__main__":
    print(json.dumps(run_medallion(), indent=2, default=str))
