"""Dataset inspection and profiling (course Session 5)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import config


def inspect_dataset(df: pd.DataFrame, name: str = "dataset") -> dict[str, Any]:
    """Run the full Session 5 inspection checklist and return structured results."""
    buffer = io.StringIO()
    df.info(buf=buffer)

    numeric = df.select_dtypes(include="number")
    categorical = df.select_dtypes(include=["object", "category", "string", "bool"])

    value_counts = {}
    for column in categorical.columns:
        top = df[column].astype(str).value_counts().head(10)
        value_counts[column] = {str(k): int(v) for k, v in top.items()}

    return {
        "name": name,
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "info": buffer.getvalue(),
        "missing": {str(k): int(v) for k, v in df.isna().sum().items()},
        "missing_total": int(df.isna().sum().sum()),
        "missing_pct": round(100 * float(df.isna().sum().sum()) / max(df.size, 1), 2),
        "duplicates": int(df.duplicated().sum()),
        "nunique": {str(k): int(v) for k, v in df.nunique(dropna=True).items()},
        "describe": numeric.describe().round(3).to_dict() if not numeric.empty else {},
        "value_counts": value_counts,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1_048_576, 2),
    }


def inspection_text(report: dict[str, Any]) -> str:
    """Human-readable summary used in notebooks and the report appendix."""
    lines = [
        f"Dataset : {report['name']}",
        f"Shape   : {report['shape']['rows']} rows x {report['shape']['columns']} columns",
        f"Missing : {report['missing_total']} cells ({report['missing_pct']}%)",
        f"Duplicate rows: {report['duplicates']}",
        f"Memory  : {report['memory_mb']} MB",
        "",
        "Columns with missing values:",
    ]
    missing = {k: v for k, v in report["missing"].items() if v}
    if missing:
        lines += [f"  - {k}: {v}" for k, v in sorted(missing.items(), key=lambda x: -x[1])]
    else:
        lines.append("  (none)")
    lines += ["", "Categorical columns:", ""]
    for column, counts in report["value_counts"].items():
        lines.append(f"  {column}: {counts}")
    return "\n".join(lines)


def save_inspection_report(report: dict[str, Any], filename: str | None = None) -> Path:
    path = config.REPORTS_DIR / (filename or f"inspection_{report['name']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def inspect_all(raw_dir: Path | None = None) -> dict[str, Any]:
    raw_dir = Path(raw_dir or config.RAW_DIR)
    tables = {
        "patients": "patients.csv",
        "encounters": "encounters.csv",
        "labs": "labs.csv",
        "clinical_notes": "clinical_notes.csv",
        "monthly_operations": "monthly_operations.csv",
    }
    reports = {}
    for name, filename in tables.items():
        df = pd.read_csv(raw_dir / filename)
        report = inspect_dataset(df, name)
        save_inspection_report(report, f"inspection_{name}.json")
        reports[name] = report
    return reports


if __name__ == "__main__":
    reports = inspect_all()
    for name, report in reports.items():
        print(inspection_text(report))
        print("-" * 70)
