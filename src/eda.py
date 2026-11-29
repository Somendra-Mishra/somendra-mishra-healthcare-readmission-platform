"""Exploratory data analysis (course Sessions 13–20).

Every figure answers a question a quality team would actually ask, and the
titles state the finding rather than the chart type.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, viz

TARGET = "readmitted_30d"


def load_frames() -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
        for name in ("patients", "encounters", "labs", "clinical_notes", "monthly_operations")
    }


def cohort_frame(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Index discharges joined with patient demographics — the EDA base table."""
    encounters = frames["encounters"]
    patients = frames["patients"]
    cohort = encounters[encounters["is_readmission"] == 0].copy()
    cohort = cohort.merge(
        patients[
            [
                "patient_id",
                "age",
                "gender",
                "city",
                "insurance_type",
                "bmi",
                "social_support_score",
                "comorbidity_count",
                "distance_to_hospital_km",
                "smoker",
            ]
        ],
        on="patient_id",
        how="left",
    )
    cohort["readmitted_label"] = cohort[TARGET].map({0: "Not readmitted", 1: "Readmitted"})
    return cohort


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def target_profile(cohort: pd.DataFrame) -> dict[str, Any]:
    counts = cohort[TARGET].value_counts().sort_index()
    return {
        "n": int(len(cohort)),
        "not_readmitted": int(counts.get(0, 0)),
        "readmitted": int(counts.get(1, 0)),
        "readmission_rate_pct": round(100 * float(cohort[TARGET].mean()), 2),
        "imbalance_ratio": round(
            float(counts.get(0, 1)) / max(float(counts.get(1, 1)), 1), 2
        ),
    }


def numeric_summary(cohort: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in columns:
        if column not in cohort.columns:
            continue
        grouped = cohort.groupby(TARGET)[column].agg(["mean", "median", "std"])
        if 0 not in grouped.index or 1 not in grouped.index:
            continue
        rows.append(
            {
                "feature": column,
                "mean_not_readmitted": round(float(grouped.loc[0, "mean"]), 3),
                "mean_readmitted": round(float(grouped.loc[1, "mean"]), 3),
                "median_not_readmitted": round(float(grouped.loc[0, "median"]), 3),
                "median_readmitted": round(float(grouped.loc[1, "median"]), 3),
                "difference": round(
                    float(grouped.loc[1, "mean"] - grouped.loc[0, "mean"]), 3
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["abs_difference"] = frame["difference"].abs()
        frame = frame.sort_values("abs_difference", ascending=False).drop(
            columns="abs_difference"
        )
    return frame.reset_index(drop=True)


def categorical_rates(
    cohort: pd.DataFrame, column: str, min_count: int = 30
) -> pd.DataFrame:
    grouped = (
        cohort.groupby(column)
        .agg(encounters=(TARGET, "size"), readmissions=(TARGET, "sum"))
        .reset_index()
    )
    grouped = grouped[grouped["encounters"] >= min_count].copy()
    grouped["readmission_rate_pct"] = (
        100 * grouped["readmissions"] / grouped["encounters"]
    ).round(2)
    return grouped.sort_values("readmission_rate_pct", ascending=False)


def correlation_matrix(cohort: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [c for c in columns if c in cohort.columns]
    numeric = cohort[available + [TARGET]].apply(pd.to_numeric, errors="coerce")
    return numeric.corr().round(3)


def segment_rates(cohort: pd.DataFrame) -> pd.DataFrame:
    """Readmission rate by age band, insurance, gender and department."""
    df = cohort.copy()
    df["age_band"] = pd.cut(
        df["age"],
        bins=[17, 39, 59, 74, 120],
        labels=["18–39", "40–59", "60–74", "75+"],
    ).astype(str)
    rows = []
    for dimension in ("age_band", "gender", "insurance_type", "department", "admission_type"):
        if dimension not in df.columns:
            continue
        grouped = (
            df.groupby(dimension)
            .agg(encounters=(TARGET, "size"), readmissions=(TARGET, "sum"))
            .reset_index()
        )
        grouped["rate_pct"] = (100 * grouped["readmissions"] / grouped["encounters"]).round(2)
        grouped["dimension"] = dimension
        grouped = grouped.rename(columns={dimension: "segment"})
        rows.append(grouped[["dimension", "segment", "encounters", "readmissions", "rate_pct"]])
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_target_balance(cohort: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt

    counts = cohort[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(
        ["Not readmitted", "Readmitted ≤30 days"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[viz.PALETTE["blue"], viz.PALETTE["red"]],
        width=0.55,
    )
    total = counts.sum()
    for bar, value in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.annotate(
            f"{value:,}\n({100 * value / total:.1f}%)",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Index discharges")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title(
        f"Only {100 * counts.get(1, 0) / total:.1f}% of discharges are readmitted — "
        "accuracy alone would be misleading",
        loc="left",
    )
    ax.grid(axis="x", visible=False)
    return viz.save(fig, "01_target_balance.png")


def fig_department_rates(cohort: pd.DataFrame) -> Path:
    rates = categorical_rates(cohort, "department")
    return viz.bar_with_rate(
        rates,
        category="department",
        rate="readmission_rate_pct",
        count="encounters",
        title="Cardiology and oncology carry the highest 30-day readmission burden",
        xlabel="Readmission rate (%)",
        filename="02_department_readmission.png",
        highlight="Cardiology",
    )


def fig_insurance_rates(cohort: pd.DataFrame) -> Path:
    rates = categorical_rates(cohort, "insurance_type")
    return viz.bar_with_rate(
        rates,
        category="insurance_type",
        rate="readmission_rate_pct",
        count="encounters",
        title="Charity and public insurance patients are readmitted more often",
        xlabel="Readmission rate (%)",
        filename="03_insurance_readmission.png",
    )


def fig_age_distribution(cohort: pd.DataFrame) -> Path:
    return viz.distribution_plot(
        cohort,
        column="age",
        target=TARGET,
        title="Readmitted patients are older on average",
        xlabel="Age (years)",
        filename="04_age_distribution.png",
    )


def fig_los_distribution(cohort: pd.DataFrame) -> Path:
    return viz.distribution_plot(
        cohort,
        column="length_of_stay_days",
        target=TARGET,
        title="Longer index stays are associated with higher readmission risk",
        xlabel="Length of stay (days)",
        filename="05_los_distribution.png",
    )


def fig_prior_admissions(cohort: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt

    grouped = (
        cohort.assign(prior=cohort["prior_admissions_12m"].clip(0, 5))
        .groupby("prior")
        .agg(encounters=(TARGET, "size"), rate=(TARGET, "mean"))
        .reset_index()
    )
    grouped["rate_pct"] = (100 * grouped["rate"]).round(2)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    bars = ax.bar(
        grouped["prior"].astype(str), grouped["rate_pct"], color=viz.PALETTE["blue"], width=0.6
    )
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.annotate(
            f"{row['rate_pct']:.1f}%\nn={int(row['encounters']):,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("Prior admissions in the previous 12 months (5 = 5 or more)")
    ax.set_ylabel("Readmission rate (%)")
    ax.set_ylim(0, grouped["rate_pct"].max() * 1.25)
    ax.set_title("Each prior admission roughly doubles readmission risk", loc="left")
    ax.grid(axis="x", visible=False)
    return viz.save(fig, "06_prior_admissions.png")


def fig_followup(cohort: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt

    df = cohort.copy()
    df["followup_group"] = np.where(
        df["followup_scheduled"] == 0,
        "No follow-up booked",
        np.where(df["days_to_followup"] <= 7, "Follow-up ≤7 days",
                 np.where(df["days_to_followup"] <= 14, "Follow-up 8–14 days", "Follow-up >14 days")),
    )
    grouped = (
        df.groupby("followup_group")
        .agg(encounters=(TARGET, "size"), rate=(TARGET, "mean"))
        .reset_index()
    )
    grouped["rate_pct"] = (100 * grouped["rate"]).round(2)
    order = ["Follow-up ≤7 days", "Follow-up 8–14 days", "Follow-up >14 days", "No follow-up booked"]
    grouped["order"] = grouped["followup_group"].map({k: i for i, k in enumerate(order)})
    grouped = grouped.sort_values("order")

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    colours = [viz.PALETTE["green"], viz.PALETTE["sky"], viz.PALETTE["orange"], viz.PALETTE["red"]]
    bars = ax.bar(grouped["followup_group"], grouped["rate_pct"], color=colours, width=0.6)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.annotate(
            f"{row['rate_pct']:.1f}%\nn={int(row['encounters']):,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Readmission rate (%)")
    ax.set_ylim(0, grouped["rate_pct"].max() * 1.28)
    ax.set_title("Patients with no booked follow-up are readmitted most often", loc="left")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    return viz.save(fig, "07_followup_effect.png")


def fig_correlation(cohort: pd.DataFrame) -> Path:
    columns = [
        "age", "bmi", "comorbidity_count", "social_support_score",
        "length_of_stay_days", "icu_days", "num_procedures", "num_medications",
        "prior_admissions_12m", "days_since_last_discharge", "readmitted_30d",
    ]
    corr = correlation_matrix(cohort, columns)
    return viz.correlation_heatmap(
        corr,
        title="No single feature dominates — readmission is multivariate",
        filename="08_correlation_heatmap.png",
    )


def fig_missingness(frames: dict[str, pd.DataFrame]) -> Path:
    return viz.missingness_plot(
        frames["patients"],
        title="After cleaning, only documented gaps remain (median-imputed for modelling)",
        filename="09_missingness.png",
    )


def fig_segment_heatmap(cohort: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = cohort.copy()
    df["age_band"] = pd.cut(
        df["age"], bins=[17, 39, 59, 74, 120], labels=["18–39", "40–59", "60–74", "75+"]
    ).astype(str)
    pivot = (
        df.pivot_table(index="age_band", columns="insurance_type", values=TARGET, aggfunc="mean")
        * 100
    ).round(1)
    pivot = pivot.reindex(["18–39", "40–59", "60–74", "75+"])
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "Rate (%)"}, ax=ax)
    ax.set_xlabel("Insurance type")
    ax.set_ylabel("Age band")
    ax.set_title("Readmission risk rises with age in every insurance group", loc="left")
    return viz.save(fig, "10_age_insurance_heatmap.png")


def fig_lab_boxplots(frames: dict[str, pd.DataFrame], cohort: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt
    import seaborn as sns

    labs = frames["labs"].merge(
        cohort[["encounter_id", TARGET]], on="encounter_id", how="inner"
    )
    tests = ["HbA1c", "Creatinine", "Sodium", "Hemoglobin"]
    labs = labs[labs["test_name"].isin(tests)]
    if labs.empty:
        return viz.save(plt.subplots(figsize=(8, 4))[0], "11_lab_distributions.png")

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=False)
    for ax, test in zip(axes, tests):
        subset = labs[labs["test_name"] == test]
        sns.boxplot(
            data=subset, x=TARGET, y="value", ax=ax, width=0.55,
            palette=[viz.PALETTE["blue"], viz.PALETTE["red"]], hue=TARGET, legend=False,
        )
        ax.set_title(test, loc="left", fontsize=11)
        ax.set_xlabel("Readmitted (0/1)")
        ax.set_ylabel("Value" if test == tests[0] else "")
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        "Lab values differ only modestly between groups — no single test is a readmission test",
        x=0.01, ha="left", fontsize=12.5,
    )
    fig.tight_layout()
    return viz.save(fig, "11_lab_distributions.png")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_eda(frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    frames = frames or load_frames()
    cohort = cohort_frame(frames)

    numeric_cols = [
        "age", "bmi", "comorbidity_count", "social_support_score",
        "distance_to_hospital_km", "length_of_stay_days", "icu_days",
        "num_procedures", "num_medications", "prior_admissions_12m",
        "prior_mean_los", "days_since_last_discharge", "days_to_followup",
    ]

    figures = [
        fig_target_balance(cohort),
        fig_department_rates(cohort),
        fig_insurance_rates(cohort),
        fig_age_distribution(cohort),
        fig_los_distribution(cohort),
        fig_prior_admissions(cohort),
        fig_followup(cohort),
        fig_correlation(cohort),
        fig_missingness(frames),
        fig_segment_heatmap(cohort),
        fig_lab_boxplots(frames, cohort),
    ]

    summary = numeric_summary(cohort, numeric_cols)
    summary.to_csv(config.REPORTS_DIR / "eda_numeric_summary.csv", index=False)
    segments = segment_rates(cohort)
    segments.to_csv(config.REPORTS_DIR / "eda_segment_rates.csv", index=False)

    payload = {
        "target_profile": target_profile(cohort),
        "top_discriminating_features": summary.head(10).to_dict(orient="records"),
        "department_rates": categorical_rates(cohort, "department").to_dict(orient="records"),
        "insurance_rates": categorical_rates(cohort, "insurance_type").to_dict(orient="records"),
        "figures": [str(p.relative_to(config.PROJECT_ROOT)) for p in figures],
    }
    (config.REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return {"cohort": cohort, "summary": payload, "figures": figures}


if __name__ == "__main__":
    output = run_eda()
    print(json.dumps(output["summary"]["target_profile"], indent=2))
    print(f"{len(output['figures'])} figures written to reports/figures/")
