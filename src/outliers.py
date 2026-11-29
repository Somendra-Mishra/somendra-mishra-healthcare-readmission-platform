"""Outlier detection and treatment (course Sessions 10 and 29).

Three complementary detectors are implemented so the report can compare them:

* **IQR** — robust, distribution-free, good for skewed clinical values.
* **Z-score** — classic, assumes approximate normality.
* **Modified Z-score** — median/MAD based, resistant to masking.

Treatment is *capping* (winsorising) rather than deletion, because dropping
clinical records silently biases a readmission model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config


@dataclass
class OutlierSummary:
    column: str
    method: str
    n_outliers: int
    pct_outliers: float
    lower_bound: float
    upper_bound: float
    min_value: float
    max_value: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "method": self.method,
            "n_outliers": self.n_outliers,
            "pct_outliers": self.pct_outliers,
            "lower_bound": round(self.lower_bound, 3),
            "upper_bound": round(self.upper_bound, 3),
            "min_value": round(self.min_value, 3),
            "max_value": round(self.max_value, 3),
        }


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    clean = series.dropna()
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def zscore_bounds(series: pd.Series, threshold: float = 3.0) -> tuple[float, float]:
    clean = series.dropna()
    mean, sd = clean.mean(), clean.std(ddof=0)
    return float(mean - threshold * sd), float(mean + threshold * sd)


def modified_zscore_bounds(series: pd.Series, threshold: float = 3.5) -> tuple[float, float]:
    clean = series.dropna()
    median = clean.median()
    mad = (clean - median).abs().median()
    if mad == 0:
        return float(clean.min()), float(clean.max())
    scale = 1.4826 * mad
    return float(median - threshold * scale), float(median + threshold * scale)


DETECTORS = {
    "iqr": iqr_bounds,
    "zscore": zscore_bounds,
    "modified_zscore": modified_zscore_bounds,
}


def detect_outliers(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "iqr",
    **kwargs: Any,
) -> tuple[pd.DataFrame, list[OutlierSummary]]:
    """Return a boolean mask frame (one column per feature) and summaries."""
    if method not in DETECTORS:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(DETECTORS)}.")
    detector = DETECTORS[method]
    mask = pd.DataFrame(index=df.index)
    summaries: list[OutlierSummary] = []

    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        low, high = detector(values, **kwargs)
        column_mask = (values < low) | (values > high)
        mask[column] = column_mask.fillna(False)
        summaries.append(
            OutlierSummary(
                column=column,
                method=method,
                n_outliers=int(column_mask.sum()),
                pct_outliers=round(100 * float(column_mask.sum()) / max(len(df), 1), 2),
                lower_bound=low,
                upper_bound=high,
                min_value=float(values.min(skipna=True)) if values.notna().any() else np.nan,
                max_value=float(values.max(skipna=True)) if values.notna().any() else np.nan,
            )
        )
    return mask, summaries


def cap_outliers(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "iqr",
    **kwargs: Any,
) -> tuple[pd.DataFrame, list[OutlierSummary]]:
    """Winsorise numeric columns to the detector's bounds."""
    df = df.copy()
    detector = DETECTORS[method]
    summaries: list[OutlierSummary] = []
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        low, high = detector(values, **kwargs)
        before_min = float(values.min(skipna=True)) if values.notna().any() else np.nan
        before_max = float(values.max(skipna=True)) if values.notna().any() else np.nan
        n_out = int(((values < low) | (values > high)).sum())
        df[column] = values.clip(lower=low, upper=high)
        summaries.append(
            OutlierSummary(
                column=column,
                method=f"{method}_capped",
                n_outliers=n_out,
                pct_outliers=round(100 * n_out / max(len(df), 1), 2),
                lower_bound=low,
                upper_bound=high,
                min_value=before_min,
                max_value=before_max,
            )
        )
    return df, summaries


def compare_methods(
    df: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Side-by-side outlier counts per detector — the Session 10 comparison."""
    rows = []
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        row: dict[str, Any] = {"column": column}
        for name, detector in DETECTORS.items():
            low, high = detector(values)
            row[name] = int(((values < low) | (values > high)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def treatment_plan(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Recommend a treatment per column based on skewness and outlier share."""
    rows = []
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            continue
        skew = float(values.skew())
        low, high = iqr_bounds(values)
        share = float(((values < low) | (values > high)).mean())
        if share < 0.01:
            action = "leave"
        elif abs(skew) > 1.0:
            action = "log1p then cap" if values.min() >= 0 else "box-cox or cap"
        else:
            action = "cap at IQR bounds"
        rows.append(
            {
                "column": column,
                "skewness": round(skew, 3),
                "outlier_pct_iqr": round(100 * share, 2),
                "recommended_treatment": action,
            }
        )
    return pd.DataFrame(rows)


def run_outlier_analysis(
    frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    if frames is None:
        frames = {
            name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
            for name in ("patients", "encounters", "labs")
        }

    patient_cols = [
        "age",
        "bmi",
        "distance_to_hospital_km",
        "social_support_score",
        "comorbidity_count",
    ]
    encounter_cols = [
        "length_of_stay_days",
        "icu_days",
        "num_procedures",
        "num_medications",
        "prior_mean_los",
    ]

    comparison = pd.concat(
        [
            compare_methods(frames["patients"], patient_cols).assign(table="patients"),
            compare_methods(frames["encounters"], encounter_cols).assign(table="encounters"),
        ],
        ignore_index=True,
    )
    comparison.to_csv(config.REPORTS_DIR / "outlier_method_comparison.csv", index=False)

    plan = pd.concat(
        [
            treatment_plan(frames["patients"], patient_cols).assign(table="patients"),
            treatment_plan(frames["encounters"], encounter_cols).assign(table="encounters"),
        ],
        ignore_index=True,
    )
    plan.to_csv(config.REPORTS_DIR / "outlier_treatment_plan.csv", index=False)

    _, lab_summaries = detect_outliers(
        frames["labs"], ["value"], method="iqr"
    )
    payload = {
        "method_comparison": comparison.to_dict(orient="records"),
        "treatment_plan": plan.to_dict(orient="records"),
        "lab_outliers": [s.as_dict() for s in lab_summaries],
    }
    (config.REPORTS_DIR / "outlier_analysis.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run_outlier_analysis()
    print(json.dumps(result, indent=2, default=str)[:3000])
