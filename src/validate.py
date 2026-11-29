"""Data validation with an explicit, machine-readable rule book.

Covers course Sessions 7, 8 and 11: schema checks, range checks, referential
integrity, business rules, and a reproducibility manifest.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import config

Severity = str  # "error" | "warning" | "info"


@dataclass
class RuleResult:
    """Outcome of a single validation rule."""

    rule: str
    table: str
    column: str
    severity: Severity
    failed_rows: int
    total_rows: int
    passed: bool
    detail: str = ""

    @property
    def failure_pct(self) -> float:
        return round(100 * self.failed_rows / max(self.total_rows, 1), 3)


@dataclass
class ValidationReport:
    """All rule results plus a summary."""

    results: list[RuleResult] = field(default_factory=list)

    def add(self, result: RuleResult) -> None:
        self.results.append(result)

    @property
    def errors(self) -> list[RuleResult]:
        return [r for r in self.results if r.severity == "error" and not r.passed]

    @property
    def warnings(self) -> list[RuleResult]:
        return [r for r in self.results if r.severity == "warning" and not r.passed]

    def summary(self) -> dict[str, Any]:
        by_severity: dict[str, dict[str, int]] = {}
        for result in self.results:
            bucket = by_severity.setdefault(result.severity, {"passed": 0, "failed": 0})
            bucket["passed" if result.passed else "failed"] += 1
        return {
            "total_rules": len(self.results),
            "by_severity": by_severity,
            "error_failures": len(self.errors),
            "warning_failures": len(self.warnings),
            "overall_status": "PASS" if not self.errors else "FAIL",
        }

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame([asdict(r) for r in self.results])
        if not frame.empty:
            frame["failure_pct"] = frame.apply(
                lambda r: round(100 * r["failed_rows"] / max(r["total_rows"], 1), 3), axis=1
            )
        return frame

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or (config.REPORTS_DIR / "validation_report.json"))
        payload = {
            "summary": self.summary(),
            "results": [asdict(r) for r in self.results],
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.to_frame().to_csv(
            config.REPORTS_DIR / "validation_results.csv", index=False
        )
        return path


# ---------------------------------------------------------------------------
# Rule builders
# ---------------------------------------------------------------------------
def _range_rule(
    df: pd.DataFrame,
    table: str,
    column: str,
    low: float | None,
    high: float | None,
    severity: Severity = "error",
) -> RuleResult:
    values = pd.to_numeric(df[column], errors="coerce")
    mask = values.isna()
    if low is not None:
        mask |= values < low
    if high is not None:
        mask |= values > high
    failed = int(mask.sum())
    return RuleResult(
        rule=f"{column}_within_bounds",
        table=table,
        column=column,
        severity=severity,
        failed_rows=failed,
        total_rows=len(df),
        passed=failed == 0,
        detail=f"expected [{low}, {high}]",
    )


def _not_null_rule(
    df: pd.DataFrame, table: str, column: str, severity: Severity = "error"
) -> RuleResult:
    failed = int(df[column].isna().sum())
    return RuleResult(
        rule=f"{column}_not_null",
        table=table,
        column=column,
        severity=severity,
        failed_rows=failed,
        total_rows=len(df),
        passed=failed == 0,
    )


def _allowed_rule(
    df: pd.DataFrame,
    table: str,
    column: str,
    allowed: list[str],
    severity: Severity = "warning",
) -> RuleResult:
    values = df[column].fillna("").astype(str).str.strip()
    failed = int((~values.isin(allowed)).sum())
    return RuleResult(
        rule=f"{column}_allowed_values",
        table=table,
        column=column,
        severity=severity,
        failed_rows=failed,
        total_rows=len(df),
        passed=failed == 0,
        detail=f"allowed={allowed}",
    )


def _unique_rule(df: pd.DataFrame, table: str, column: str) -> RuleResult:
    failed = int(df[column].duplicated().sum())
    return RuleResult(
        rule=f"{column}_unique",
        table=table,
        column=column,
        severity="error",
        failed_rows=failed,
        total_rows=len(df),
        passed=failed == 0,
    )


def _custom_rule(
    df: pd.DataFrame,
    table: str,
    name: str,
    mask: pd.Series,
    severity: Severity = "error",
    column: str = "",
    detail: str = "",
) -> RuleResult:
    failed = int(mask.fillna(False).sum())
    return RuleResult(
        rule=name,
        table=table,
        column=column,
        severity=severity,
        failed_rows=failed,
        total_rows=len(df),
        passed=failed == 0,
        detail=detail,
    )


# ---------------------------------------------------------------------------
# Validation suite
# ---------------------------------------------------------------------------
def validate_all(frames: dict[str, pd.DataFrame]) -> ValidationReport:
    report = ValidationReport()
    patients = frames["patients"]
    encounters = frames["encounters"]
    labs = frames["labs"]
    notes = frames["clinical_notes"]
    monthly = frames["monthly_operations"]

    # --- Patients -------------------------------------------------------
    report.add(_unique_rule(patients, "patients", "patient_id"))
    report.add(_range_rule(patients, "patients", "age", 18, 110))
    report.add(_range_rule(patients, "patients", "bmi", 10, 60, severity="warning"))
    report.add(_range_rule(patients, "patients", "social_support_score", 1, 10))
    report.add(_range_rule(patients, "patients", "comorbidity_count", 0, 15))
    report.add(_range_rule(patients, "patients", "distance_to_hospital_km", 0, 150))
    report.add(_allowed_rule(patients, "patients", "gender", config.GENDERS))
    report.add(_allowed_rule(patients, "patients", "insurance_type", config.INSURANCE_TYPES))
    report.add(_allowed_rule(patients, "patients", "city", config.CITIES + ["Unknown"]))
    report.add(_not_null_rule(patients, "patients", "birth_date"))
    report.add(
        _custom_rule(
            patients,
            "patients",
            "birth_date_in_past",
            pd.to_datetime(patients["birth_date"], errors="coerce")
            > pd.Timestamp(config.STUDY_END),
            column="birth_date",
            detail="no future birth dates",
        )
    )

    # --- Encounters -----------------------------------------------------
    report.add(_unique_rule(encounters, "encounters", "encounter_id"))
    report.add(_range_rule(encounters, "encounters", "length_of_stay_days", 1, 60))
    report.add(_range_rule(encounters, "encounters", "icu_days", 0, 60))
    report.add(_range_rule(encounters, "encounters", "num_medications", 0, 40))
    report.add(_range_rule(encounters, "encounters", "num_procedures", 0, 20))
    report.add(_allowed_rule(encounters, "encounters", "department", config.DEPARTMENTS))
    report.add(
        _allowed_rule(encounters, "encounters", "admission_type", config.ADMISSION_TYPES)
    )
    report.add(
        _allowed_rule(
            encounters,
            "encounters",
            "discharge_disposition",
            config.DISPOSITIONS + ["Unknown"],
        )
    )
    report.add(
        _custom_rule(
            encounters,
            "encounters",
            "icu_days_le_los",
            encounters["icu_days"] > encounters["length_of_stay_days"],
            column="icu_days",
            detail="ICU days cannot exceed length of stay",
        )
    )
    report.add(
        _custom_rule(
            encounters,
            "encounters",
            "discharge_after_admission",
            pd.to_datetime(encounters["discharge_date"], errors="coerce")
            < pd.to_datetime(encounters["admission_date"], errors="coerce"),
            column="discharge_date",
        )
    )
    report.add(
        _custom_rule(
            encounters,
            "encounters",
            "followup_days_only_when_scheduled",
            (encounters["followup_scheduled"] == 0)
            & encounters["days_to_followup"].notna(),
            column="days_to_followup",
            severity="warning",
        )
    )
    report.add(
        _custom_rule(
            encounters,
            "encounters",
            "target_is_binary_or_missing",
            ~encounters["readmitted_30d"].isin([0, 1]) & encounters["readmitted_30d"].notna(),
            column="readmitted_30d",
            detail="index encounters carry 0/1; readmission encounters carry NaN",
        )
    )

    # --- Referential integrity ------------------------------------------
    patient_ids = set(patients["patient_id"])
    orphan_encounters = ~encounters["patient_id"].isin(patient_ids)
    report.add(
        _custom_rule(
            encounters,
            "encounters",
            "encounter_patient_exists",
            orphan_encounters,
            column="patient_id",
            detail="every encounter must reference a known patient",
        )
    )
    encounter_ids = set(encounters["encounter_id"])
    report.add(
        _custom_rule(
            labs,
            "labs",
            "lab_encounter_exists",
            ~labs["encounter_id"].isin(encounter_ids),
            column="encounter_id",
        )
    )
    report.add(
        _custom_rule(
            notes,
            "clinical_notes",
            "note_encounter_exists",
            ~notes["encounter_id"].isin(encounter_ids),
            column="encounter_id",
        )
    )

    # --- Labs -----------------------------------------------------------
    report.add(_unique_rule(labs, "labs", "lab_id"))
    report.add(
        _custom_rule(
            labs,
            "labs",
            "lab_value_positive",
            pd.to_numeric(labs["value"], errors="coerce") <= 0,
            column="value",
        )
    )
    report.add(
        _custom_rule(
            labs,
            "labs",
            "lab_test_known",
            ~labs["test_name"].isin(config.LAB_TESTS),
            column="test_name",
        )
    )

    # --- Notes ----------------------------------------------------------
    report.add(_unique_rule(notes, "clinical_notes", "note_id"))
    report.add(
        _custom_rule(
            notes,
            "clinical_notes",
            "note_text_non_empty",
            notes["note_text"].fillna("").astype(str).str.strip() == "",
            column="note_text",
        )
    )

    # --- Monthly operations ---------------------------------------------
    report.add(_range_rule(monthly, "monthly_operations", "bed_occupancy_pct", 0, 100))
    report.add(
        _custom_rule(
            monthly,
            "monthly_operations",
            "readmissions_le_admissions",
            monthly["readmissions"] > monthly["admissions"],
        )
    )

    return report


# ---------------------------------------------------------------------------
# Reproducibility manifest (Session 11)
# ---------------------------------------------------------------------------
def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def reproducibility_manifest(raw_dir: Path | None = None) -> dict[str, Any]:
    raw_dir = Path(raw_dir or config.RAW_DIR)
    files = sorted(p for p in raw_dir.iterdir() if p.is_file())
    return {
        "seed": config.SEED,
        "random_state": config.RANDOM_STATE,
        "python_version": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "study_window": [config.STUDY_START, config.STUDY_END],
        "files": {
            p.name: {"size_bytes": p.stat().st_size, "sha256_16": file_checksum(p)}
            for p in files
        },
    }


def run_validation(frames: dict[str, pd.DataFrame] | None = None) -> ValidationReport:
    if frames is None:
        frames = {
            name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
            for name in (
                "patients",
                "encounters",
                "labs",
                "clinical_notes",
                "monthly_operations",
            )
        }
    report = validate_all(frames)
    report.save()
    manifest = reproducibility_manifest()
    (config.REPORTS_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = run_validation()
    print(json.dumps(result.summary(), indent=2))
    print(result.to_frame().to_string(index=False))
