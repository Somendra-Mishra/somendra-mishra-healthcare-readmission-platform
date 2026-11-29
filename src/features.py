"""Feature engineering (course Sessions 25–34).

The pipeline is deliberately explicit and leakage-aware:

1. **Cohort** — index discharges only, adults, valid LOS, one per patient per
   30-day window.
2. **Lab aggregation** — long → wide (mean/min/max/abnormal count per test).
3. **Note aggregation** — clinical keyword flags plus concatenated text.
4. **Temporal** — month, weekday, weekend, season.
5. **Utilisation** — prior admissions, prior mean LOS, days since discharge,
   all computed strictly from earlier encounters.
6. **Encoding** — one-hot for nominal, ordinal for ordered categories.

Every derived column is documented in ``FEATURE_DOCUMENTATION`` so the report
and the model card stay in sync with the code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .text_features import extract_clinical_flags, build_tfidf

FEATURE_DOCUMENTATION: dict[str, str] = {
    "age": "Age in years at study end.",
    "bmi": "Body-mass index.",
    "comorbidity_count": "Documented comorbidities.",
    "social_support_score": "1 (low) to 10 (high).",
    "distance_to_hospital_km": "Home-to-hospital distance.",
    "length_of_stay_days": "Index admission length of stay.",
    "icu_days": "ICU days during the index admission.",
    "num_procedures": "Procedures during the index admission.",
    "num_medications": "Medications on the discharge list.",
    "prior_admissions_12m": "Admissions in the 365 days before the index admission.",
    "prior_mean_los": "Mean LOS of prior admissions.",
    "days_since_last_discharge": "Days since the previous discharge (999 if none).",
    "abnormal_lab_count": "Number of out-of-range lab results.",
    "admission_month": "Calendar month of admission (1–12).",
    "admission_dayofweek": "Weekday of admission (0=Mon).",
    "is_weekend_admission": "1 if admitted Saturday or Sunday.",
    "followup_scheduled": "1 if a follow-up appointment was booked.",
    "polypharmacy": "1 if 10 or more medications.",
    "prolonged_los": "1 if LOS > 7 days.",
    "icu_flag": "1 if any ICU days.",
    "followup_gap_flag": "1 if follow-up is booked more than 14 days out or missing.",
    "lives_alone_flag": "1 if the note or social score indicates living alone.",
    "noncompliance_flag": "1 if the notes mention medication non-compliance.",
    "breathlessness_flag": "1 if the notes mention shortness of breath.",
}

LEAKAGE_NOTE = (
    "readmission_diagnosis, post_discharge_call_completed and "
    "case_manager_assigned_after_readmission are generated only after the "
    "outcome and are therefore excluded from all feature sets."
)


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------
def build_cohort(encounters: pd.DataFrame) -> pd.DataFrame:
    """Select index discharges eligible for 30-day readmission modelling."""
    df = encounters.copy()
    df["admission_date"] = pd.to_datetime(df["admission_date"], errors="coerce")
    df["discharge_date"] = pd.to_datetime(df["discharge_date"], errors="coerce")

    n0 = len(df)
    cohort = df[df["is_readmission"] == 0].copy()
    n_index = len(cohort)

    cohort = cohort[cohort["length_of_stay_days"].between(1, 60)]
    n_los = len(cohort)

    cohort = cohort[cohort["discharge_date"].notna() & cohort["admission_date"].notna()]
    cohort = cohort[cohort["readmitted_30d"].isin([0, 1])]
    n_target = len(cohort)

    # One index encounter per patient per 30-day window: keep the first
    # discharge in each window so a patient cannot contribute two rows that
    # describe the same care episode.
    cohort = cohort.sort_values(["patient_id", "discharge_date"])
    cohort["_window"] = (
        cohort.groupby("patient_id")["discharge_date"].transform(
            lambda s: (s - s.min()).dt.days // 30
        )
    )
    cohort = cohort.drop_duplicates(subset=["patient_id", "_window"], keep="first")
    cohort = cohort.drop(columns="_window")
    n_dedup = len(cohort)

    cohort.attrs["cohort_funnel"] = {
        "all_encounters": int(n0),
        "index_encounters": int(n_index),
        "valid_los": int(n_los),
        "valid_target": int(n_target),
        "after_window_dedup": int(n_dedup),
        "readmission_rate": round(float(cohort["readmitted_30d"].mean()), 4),
        "unique_patients": int(cohort["patient_id"].nunique()),
    }
    return cohort.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Lab aggregation
# ---------------------------------------------------------------------------
def aggregate_labs(labs: pd.DataFrame) -> pd.DataFrame:
    """Long lab table -> one row per encounter with per-test statistics."""
    df = labs.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])

    bounds = {
        name: (spec["low"], spec["high"]) for name, spec in config.LAB_TESTS.items()
    }
    df["abnormal"] = [
        int(not (bounds[t][0] <= v <= bounds[t][1])) if t in bounds else 0
        for t, v in zip(df["test_name"], df["value"])
    ]

    grouped = df.groupby(["encounter_id", "test_name"])["value"]
    wide = grouped.agg(["mean", "min", "max"]).unstack("test_name")
    wide.columns = [
        f"lab_{test.lower().replace(' ', '_')}_{stat}" for stat, test in wide.columns
    ]

    counts = df.groupby("encounter_id").agg(
        abnormal_lab_count=("abnormal", "sum"),
        lab_test_count=("value", "size"),
        lab_test_variety=("test_name", "nunique"),
    )
    return wide.join(counts, how="outer").reset_index()


# ---------------------------------------------------------------------------
# Note aggregation
# ---------------------------------------------------------------------------
def aggregate_notes(notes: pd.DataFrame) -> pd.DataFrame:
    """One row per encounter: concatenated text, length, and clinical flags."""
    df = notes.copy()
    df["note_text"] = df["note_text"].fillna("").astype(str)

    combined = (
        df.sort_values("note_date")
        .groupby("encounter_id")["note_text"]
        .apply(lambda texts: " ".join(texts))
        .rename("note_text")
    )
    frame = combined.to_frame()
    frame["note_char_len"] = frame["note_text"].str.len()
    frame["note_word_count"] = frame["note_text"].str.split().str.len()
    flags = frame["note_text"].apply(extract_clinical_flags).apply(pd.Series)
    frame = frame.join(flags)
    frame["has_note"] = 1
    return frame.reset_index()


# ---------------------------------------------------------------------------
# Temporal
# ---------------------------------------------------------------------------
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    admission = pd.to_datetime(df["admission_date"], errors="coerce")
    df["admission_month"] = admission.dt.month
    df["admission_dayofweek"] = admission.dt.day_of_week
    df["admission_quarter"] = admission.dt.quarter
    df["admission_year"] = admission.dt.year
    df["is_weekend_admission"] = admission.dt.day_of_week.isin([5, 6]).astype(int)

    month = df["admission_month"]
    df["season"] = pd.cut(
        month,
        bins=[0, 2, 5, 8, 11, 12],
        labels=["Winter", "Spring", "Summer", "Monsoon", "Winter"],
        ordered=False,
    ).astype(str)
    return df


# ---------------------------------------------------------------------------
# Utilisation features
# ---------------------------------------------------------------------------
def add_utilisation_features(
    cohort: pd.DataFrame, all_encounters: pd.DataFrame
) -> pd.DataFrame:
    """Prior-utilisation features computed only from earlier encounters.

    ``prior_admissions_12m`` and ``days_since_last_discharge`` are already
    generated per encounter in a leakage-safe way. Here we recompute them from
    the encounter history to prove the logic is reproducible from raw data
    rather than trusted from the generator.
    """
    df = cohort.copy()
    history = all_encounters.copy()
    history["admission_date"] = pd.to_datetime(history["admission_date"], errors="coerce")
    history["discharge_date"] = pd.to_datetime(history["discharge_date"], errors="coerce")
    history = history.sort_values(["patient_id", "admission_date"])

    prior_counts: list[int] = []
    prior_los: list[float] = []
    days_since: list[int] = []

    by_patient = {pid: grp for pid, grp in history.groupby("patient_id")}
    for row in df.itertuples(index=False):
        grp = by_patient.get(row.patient_id)
        if grp is None:
            prior_counts.append(0)
            prior_los.append(0.0)
            days_since.append(999)
            continue
        admission = pd.Timestamp(row.admission_date)
        earlier = grp[grp["discharge_date"] < admission]
        if earlier.empty:
            prior_counts.append(0)
            prior_los.append(0.0)
            days_since.append(999)
        else:
            window = earlier[earlier["discharge_date"] >= admission - pd.Timedelta(days=365)]
            prior_counts.append(int(len(window)))
            prior_los.append(round(float(earlier["length_of_stay_days"].mean()), 2))
            days_since.append(int((admission - earlier["discharge_date"].max()).days))

    df["prior_admissions_12m"] = prior_counts
    df["prior_mean_los"] = prior_los
    df["days_since_last_discharge"] = days_since
    return df


# ---------------------------------------------------------------------------
# Derived clinical flags
# ---------------------------------------------------------------------------
def add_derived_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["polypharmacy"] = (df["num_medications"] >= 10).astype(int)
    df["prolonged_los"] = (df["length_of_stay_days"] > 7).astype(int)
    df["icu_flag"] = (df["icu_days"] > 0).astype(int)
    df["followup_scheduled"] = (
        pd.to_numeric(df["followup_scheduled"], errors="coerce").fillna(0).astype(int)
    )
    gap = pd.to_numeric(df["days_to_followup"], errors="coerce")
    df["followup_gap_flag"] = (
        (df["followup_scheduled"] == 0) | (gap > 14) | gap.isna()
    ).astype(int)
    df["days_to_followup"] = gap

    # Note-derived flags fall back to the structured social score.
    if "lives_alone_flag" not in df.columns:
        df["lives_alone_flag"] = 0
    df["lives_alone_flag"] = (
        df["lives_alone_flag"].fillna(0).astype(int)
        | (df["social_support_score"] <= 3).astype(int)
    )
    for flag in ("noncompliance_flag", "breathlessness_flag"):
        if flag not in df.columns:
            df[flag] = 0
        df[flag] = df[flag].fillna(0).astype(int)
    return df


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def build_feature_frame(
    frames: dict[str, pd.DataFrame],
    include_text: bool = True,
) -> pd.DataFrame:
    """Merge every source into a single modelling frame."""
    encounters = frames["encounters"]
    patients = frames["patients"]
    labs = frames["labs"]
    notes = frames["clinical_notes"]

    cohort = build_cohort(encounters)
    cohort = add_utilisation_features(cohort, encounters)

    patient_cols = [
        "patient_id",
        "age",
        "gender",
        "city",
        "region",
        "insurance_type",
        "bmi",
        "smoker",
        "primary_language",
        "distance_to_hospital_km",
        "social_support_score",
        "comorbidity_count",
    ]
    merged = cohort.merge(
        patients[patient_cols], on="patient_id", how="left", validate="many_to_one"
    )

    lab_features = aggregate_labs(labs)
    merged = merged.merge(lab_features, on="encounter_id", how="left")

    note_features = aggregate_notes(notes)
    merged = merged.merge(note_features, on="encounter_id", how="left")
    if "has_note" not in merged.columns:
        merged["has_note"] = 0
    merged["has_note"] = merged["has_note"].fillna(0).astype(int)
    for column in ("note_char_len", "note_word_count"):
        merged[column] = merged[column].fillna(0)

    merged = add_temporal_features(merged)
    merged = add_derived_flags(merged)

    merged.attrs["cohort_funnel"] = cohort.attrs.get("cohort_funnel", {})
    return merged


def fill_missing(df: pd.DataFrame, numeric_strategy: str = "median") -> pd.DataFrame:
    """Fill numeric gaps and give every lab column a 'not measured' signal."""
    df = df.copy()
    lab_columns = [c for c in df.columns if c.startswith("lab_")]
    for column in lab_columns:
        df[f"{column}_missing"] = df[column].isna().astype(int)

    numeric = df.select_dtypes(include="number").columns
    for column in numeric:
        if df[column].isna().any():
            fill = df[column].median() if numeric_strategy == "median" else df[column].mean()
            df[column] = df[column].fillna(fill)

    categorical = df.select_dtypes(include=["object", "string", "category"]).columns
    for column in categorical:
        if df[column].isna().any():
            mode = df[column].mode(dropna=True)
            df[column] = df[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df


def encode_categoricals(
    df: pd.DataFrame, one_hot: bool = True, max_cardinality: int = 12
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One-hot encode low-cardinality nominal columns, label-encode the rest."""
    df = df.copy()
    nominal = [
        c
        for c in config.CATEGORICAL_FEATURES + ["region", "season"]
        if c in df.columns
    ]
    encoding_log: dict[str, Any] = {"one_hot": [], "label": [], "dropped": []}

    to_drop = [
        c
        for c in nominal
        if df[c].nunique(dropna=False) > max_cardinality
    ]
    encoding_log["dropped"] = to_drop
    nominal = [c for c in nominal if c not in to_drop]

    if one_hot:
        dummies = pd.get_dummies(df[nominal], prefix=nominal, drop_first=True, dtype=int)
        df = pd.concat([df.drop(columns=nominal), dummies], axis=1)
        encoding_log["one_hot"] = nominal
    else:
        for column in nominal:
            df[column] = df[column].astype("category").cat.codes
            encoding_log["label"].append(column)
    return df, encoding_log


def select_model_columns(df: pd.DataFrame, include_text: bool = True) -> list[str]:
    """Return the modelling columns, explicitly excluding leakage and IDs."""
    blocked = set(config.ID_COLUMNS) | set(config.LEAKAGE_COLUMNS) | {
        "readmitted_30d",
        "admission_date",
        "discharge_date",
        "readmission_date",
        "note_text",
        "note_date",
        "note_type",
        "month",
        "month_date",
        "patient_name",
        "birth_date",
        "is_readmission",
        "parent_encounter_id",
        "has_note",
        "admission_quarter",
        "admission_year",
    }
    if not include_text:
        blocked |= {"note_char_len", "note_word_count"}

    return [
        column
        for column in df.columns
        if column not in blocked
        and pd.api.types.is_numeric_dtype(df[column])
        and not column.startswith("_")
    ]


# ---------------------------------------------------------------------------
# End-to-end feature build
# ---------------------------------------------------------------------------
def build_modeling_dataset(
    frames: dict[str, pd.DataFrame] | None = None,
    include_text: bool = True,
) -> dict[str, Any]:
    if frames is None:
        frames = {
            name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
            for name in ("patients", "encounters", "labs", "clinical_notes")
        }

    raw_features = build_feature_frame(frames, include_text=include_text)
    funnel = raw_features.attrs.get("cohort_funnel", {})

    # Ensure every documented feature exists before selection.
    for column in config.NUMERIC_FEATURES + config.BINARY_FEATURES:
        if column not in raw_features.columns:
            raw_features[column] = 0
    for column in config.CATEGORICAL_FEATURES:
        if column not in raw_features.columns:
            raw_features[column] = "Unknown"

    # --- Frame with categoricals intact: consumed by the ColumnTransformer ---
    declared = (
        config.NUMERIC_FEATURES + config.BINARY_FEATURES + config.CATEGORICAL_FEATURES
    )
    model_columns = [c for c in declared if c in raw_features.columns]
    model_frame = raw_features[
        model_columns + ["readmitted_30d", "patient_id"]
    ].copy()

    # Preserve the lab columns the aggregation produced but that were not in the
    # declared list, so nothing useful is silently lost.
    extra_lab = [
        c
        for c in raw_features.columns
        if c.startswith("lab_") and c not in model_columns
    ]
    for column in extra_lab:
        model_frame[column] = raw_features[column]

    missing_cols = [
        c
        for c in config.NUMERIC_FEATURES + config.BINARY_FEATURES + config.CATEGORICAL_FEATURES
        if c not in raw_features.columns
    ]

    # --- Fully encoded numeric matrix: used for correlation/PCA/reduction ---
    filled = fill_missing(raw_features)
    encoded, encoding_log = encode_categoricals(filled)
    feature_cols = select_model_columns(encoded, include_text=include_text)
    one_hot_cols = [
        c
        for c in encoded.columns
        if any(c.startswith(f"{nominal}_") for nominal in encoding_log["one_hot"])
    ]
    final_cols = sorted(set(feature_cols) | set(one_hot_cols))
    X = encoded[final_cols].copy()
    y = encoded["readmitted_30d"].astype(int)
    groups = encoded["patient_id"]

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_frame.to_parquet(
        config.PROCESSED_DIR / "readmission_model_frame.parquet", index=False
    )
    pd.concat(
        [X, y.rename("readmitted_30d"), groups.rename("patient_id")], axis=1
    ).to_parquet(config.PROCESSED_DIR / "readmission_features.parquet", index=False)

    metadata = {
        "rows": int(len(model_frame)),
        "features": int(len(model_columns) + len(extra_lab)),
        "encoded_features": int(X.shape[1]),
        "target_rate": round(float(y.mean()), 4),
        "cohort_funnel": funnel,
        "feature_columns": model_columns + extra_lab,
        "encoded_feature_columns": final_cols,
        "numeric_features": [c for c in config.NUMERIC_FEATURES if c in model_frame.columns],
        "binary_features": [c for c in config.BINARY_FEATURES if c in model_frame.columns],
        "categorical_features": [c for c in config.CATEGORICAL_FEATURES if c in model_frame.columns],
        "encoding": encoding_log,
        "missing_feature_columns": missing_cols,
        "leakage_excluded": config.LEAKAGE_COLUMNS,
        "leakage_note": LEAKAGE_NOTE,
        "feature_documentation": FEATURE_DOCUMENTATION,
    }
    (config.REPORTS_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    return {
        "frame": model_frame,
        "X": X,
        "y": y,
        "groups": groups,
        "metadata": metadata,
    }


if __name__ == "__main__":
    result = build_modeling_dataset()
    meta = result["metadata"]
    print(json.dumps({k: meta[k] for k in ("rows", "features", "encoded_features", "target_rate", "cohort_funnel")}, indent=2))
    print("numeric:", len(meta["numeric_features"]), "binary:", len(meta["binary_features"]), "categorical:", len(meta["categorical_features"]))
