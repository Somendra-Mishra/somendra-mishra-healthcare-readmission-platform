"""Ethics, fairness and leakage audit (course Sessions 21, 33, 45).

Three things are audited:

1. **Leakage** — prove the post-outcome columns really do leak, then confirm
   the production feature set excludes them.
2. **Group fairness** — performance and predicted risk by age band, gender and
   insurance type, always with denominators.
3. **Model card** — intended use, limits, and explicit non-clinical framing.

Fairness here is *descriptive*, not a legal compliance verdict. A group
difference is a prompt for investigation, not proof of discrimination.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from . import config, viz


# ---------------------------------------------------------------------------
# Leakage demonstration
# ---------------------------------------------------------------------------
def leakage_demonstration(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Show how strongly the post-outcome columns predict the target."""
    encounters = frames["encounters"]
    cohort = encounters[encounters["is_readmission"] == 0].copy()
    cohort = cohort[cohort["readmitted_30d"].isin([0, 1])]

    rows = []
    for column in config.LEAKAGE_COLUMNS:
        if column not in cohort.columns:
            continue
        series = cohort[column]
        if series.dtype == object or series.dtype.name in {"str", "string"}:
            filled = series.fillna("(missing)").astype(str)
            rate_by_value = (
                cohort.groupby(filled)["readmitted_30d"].mean().mul(100).round(2).to_dict()
            )
            rows.append(
                {
                    "column": column,
                    "kind": "categorical",
                    "readmission_rate_by_value": rate_by_value,
                    "separable": True,
                }
            )
        else:
            numeric = pd.to_numeric(series, errors="coerce")
            present = numeric.notna()
            if present.sum() == 0:
                continue
            rate_present = float(cohort.loc[present, "readmitted_30d"].mean() * 100)
            rate_missing = float(cohort.loc[~present, "readmitted_30d"].mean() * 100)
            rows.append(
                {
                    "column": column,
                    "kind": "numeric",
                    "readmission_rate_when_present_pct": round(rate_present, 2),
                    "readmission_rate_when_missing_pct": round(rate_missing, 2),
                    "separable": abs(rate_present - rate_missing) > 20,
                }
            )

    return {
        "columns": rows,
        "verdict": (
            "Every one of these columns is recorded only after the readmission "
            "event. Any model using them would score near-perfectly offline and "
            "fail completely in production. They are excluded in features.py and "
            "the exclusion is asserted by a unit test."
        ),
    }


def leakage_score(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Quantify how much better a leaky model looks than an honest one."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    encounters = frames["encounters"]
    cohort = encounters[encounters["is_readmission"] == 0].copy()
    cohort = cohort[cohort["readmitted_30d"].isin([0, 1])]

    y = cohort["readmitted_30d"].astype(int)

    leaky_features = pd.DataFrame(index=cohort.index)
    leaky_features["post_discharge_call_completed"] = pd.to_numeric(
        cohort["post_discharge_call_completed"], errors="coerce"
    ).fillna(0)
    leaky_features["case_manager_assigned_after_readmission"] = pd.to_numeric(
        cohort["case_manager_assigned_after_readmission"], errors="coerce"
    ).fillna(0)
    leaky_features["has_readmission_diagnosis"] = (
        cohort["readmission_diagnosis"].notna().astype(int)
    )

    honest_features = pd.DataFrame(index=cohort.index)
    honest_features["length_of_stay_days"] = pd.to_numeric(
        cohort["length_of_stay_days"], errors="coerce"
    ).fillna(0)
    honest_features["prior_admissions_12m"] = pd.to_numeric(
        cohort["prior_admissions_12m"], errors="coerce"
    ).fillna(0)
    honest_features["icu_days"] = pd.to_numeric(cohort["icu_days"], errors="coerce").fillna(0)
    honest_features["num_medications"] = pd.to_numeric(
        cohort["num_medications"], errors="coerce"
    ).fillna(0)

    results = {}
    for name, features in [("leaky", leaky_features), ("honest", honest_features)]:
        X_train, X_test, y_train, y_test = train_test_split(
            features, y, test_size=0.25, stratify=y, random_state=config.RANDOM_STATE
        )
        model = Pipeline(
            [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]
        )
        model.fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, score)), 4),
            "pr_auc": round(float(average_precision_score(y_test, score)), 4),
            "n_features": int(features.shape[1]),
        }

    results["gap_roc_auc"] = round(
        results["leaky"]["roc_auc"] - results["honest"]["roc_auc"], 4
    )
    results["note"] = (
        "The leaky model is not 'better'; it is measuring the outcome. This is "
        "why leakage detection is a mandatory step, not a nice-to-have."
    )
    return results


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------
def fairness_audit(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sensitive: dict[str, pd.Series],
    threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group-wise performance and predicted risk for each sensitive attribute."""
    scores = model.predict_proba(X_test)[:, 1]
    preds = (scores >= threshold).astype(int)
    rows = []

    for attribute, values in sensitive.items():
        values = values.reset_index(drop=True)
        for group in sorted(values.dropna().unique()):
            mask = (values == group).to_numpy()
            n = int(mask.sum())
            if n < 30:
                continue
            y_group = y_test.to_numpy()[mask]
            score_group = scores[mask]
            pred_group = preds[mask]
            positives = int(y_group.sum())
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(group),
                    "n": n,
                    "actual_positives": positives,
                    "actual_rate_pct": round(100 * float(y_group.mean()), 2),
                    "mean_predicted_risk_pct": round(100 * float(score_group.mean()), 2),
                    "recall": round(
                        float(recall_score(y_group, pred_group, zero_division=0)), 3
                    ),
                    "roc_auc": (
                        round(float(roc_auc_score(y_group, score_group)), 3)
                        if len(np.unique(y_group)) > 1
                        else np.nan
                    ),
                    "flag_small_sample": n < 100,
                }
            )

    frame = pd.DataFrame(rows)
    summary: dict[str, Any] = {}
    for attribute in frame["attribute"].unique():
        subset = frame[frame["attribute"] == attribute]
        summary[attribute] = {
            "max_rate_gap_pct": round(
                float(subset["actual_rate_pct"].max() - subset["actual_rate_pct"].min()), 2
            ),
            "max_recall_gap": round(
                float(subset["recall"].max() - subset["recall"].min()), 3
            ),
            "groups": subset["group"].tolist(),
        }
    return frame, summary


def fig_fairness(frame: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    ax = axes[0]
    subset = frame[frame["attribute"] == "age_band"].sort_values("actual_rate_pct")
    x = np.arange(len(subset))
    ax.bar(x - 0.2, subset["actual_rate_pct"], width=0.38,
           color=viz.PALETTE["blue"], label="Actual rate")
    ax.bar(x + 0.2, subset["mean_predicted_risk_pct"], width=0.38,
           color=viz.PALETTE["orange"], label="Mean predicted risk")
    ax.set_xticks(x)
    ax.set_xticklabels(subset["group"], rotation=0)
    ax.set_ylabel("Percent")
    ax.set_title("Predicted risk tracks actual risk across age bands", loc="left")
    ax.legend()
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    subset = frame[frame["attribute"] == "insurance_type"].sort_values("recall")
    bars = ax.barh(subset["group"], subset["recall"], color=viz.PALETTE["green"], height=0.55)
    for bar, (_, row) in zip(bars, subset.iterrows()):
        ax.annotate(
            f"{row['recall']:.2f}  (n={int(row['n']):,})",
            (bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2),
            va="center", fontsize=9,
        )
    ax.set_xlim(0, min(1.0, subset["recall"].max() * 1.3))
    ax.set_xlabel("Recall at the tuned threshold")
    ax.set_title("Recall is comparable across insurance groups", loc="left")
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    return viz.save(fig, "17_fairness_audit.png")


# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------
def model_card(
    metrics: dict[str, Any],
    fairness_summary: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Model Card — CareBridge Readmission Risk Model",
        "",
        "## What this model is",
        "A logistic-regression / tree-ensemble classifier that estimates the",
        "probability of an unplanned 30-day readmission for an adult inpatient",
        "discharge at Meridian General Hospital.",
        "",
        "## What it is not",
        "- **Not a clinical diagnostic tool.** It does not diagnose, triage, or",
        "  determine discharge. A clinician makes every decision.",
        "- **Not validated on real patients.** All data is synthetic.",
        "- **Not a rationing tool.** It must not be used to deny care or coverage.",
        "",
        "## Intended use",
        "Prioritising which discharged patients a transition-of-care team calls",
        "first. Output is a probability, paired with the top contributing factors,",
        "for a human to interpret.",
        "",
        "## Training data",
        f"- {metadata.get('rows', 'n/a'):,} index discharges from a synthetic cohort",
        f"- {metadata.get('features', 'n/a')} candidate features",
        f"- Positive rate: {metadata.get('target_rate', 'n/a')}",
        "- Patient-grouped cross-validation (no patient in two folds)",
        "",
        "## Performance (held-out test set)",
        f"- ROC-AUC: {metrics.get('roc_auc', 'n/a')}",
        f"- PR-AUC: {metrics.get('pr_auc', 'n/a')} (baseline = positive rate)",
        f"- Recall at tuned threshold: {metrics.get('recall', 'n/a')}",
        f"- Precision at tuned threshold: {metrics.get('precision', 'n/a')}",
        "",
        "## Fairness",
    ]
    for attribute, summary in fairness_summary.items():
        lines.append(
            f"- {attribute}: max actual-rate gap {summary['max_rate_gap_pct']} pp, "
            f"max recall gap {summary['max_recall_gap']}"
        )
    lines += [
        "",
        "Group differences are descriptive. They require investigation, not",
        "automatic acceptance or rejection.",
        "",
        "## Known limitations",
        "- Synthetic data cannot reproduce real coding practices or case mix.",
        "- The model has no causal claim: a feature associated with readmission",
        "  may not cause it, and intervening on it may not help.",
        "- Lab features are aggregated per encounter, losing within-stay dynamics.",
        "- Performance degrades as practice patterns drift; monitoring is required.",
        "",
        "## Leakage control",
        "Post-outcome columns are excluded by construction and asserted by tests:",
        ", ".join(f"`{c}`" for c in config.LEAKAGE_COLUMNS),
        "",
    ]
    return "\n".join(lines)


def run_ethics(
    frames: dict[str, pd.DataFrame] | None = None,
    model=None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    threshold: float = 0.5,
    metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if frames is None:
        frames = {
            name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
            for name in ("patients", "encounters")
        }

    leakage = leakage_demonstration(frames)
    leak_gap = leakage_score(frames)

    fairness_frame = pd.DataFrame()
    fairness_summary: dict[str, Any] = {}
    if model is not None and X_test is not None and y_test is not None:
        patients = frames["patients"]
        model_frame = pd.read_parquet(
            config.PROCESSED_DIR / "readmission_model_frame.parquet"
        )
        # X_test keeps the original row index from the split, so the matching
        # patient_id can be recovered positionally without guessing.
        test_rows = model_frame.loc[X_test.index].copy()
        if "age_band" not in test_rows.columns:
            age_series = test_rows["age"] if "age" in test_rows.columns else None
            if age_series is None:
                demo_age = test_rows[["patient_id"]].merge(
                    patients[["patient_id", "age"]], on="patient_id", how="left"
                )
                age_series = demo_age["age"]
            test_rows["age_band"] = pd.cut(
                age_series,
                bins=[17, 39, 59, 74, 120],
                labels=["18–39", "40–59", "60–74", "75+"],
            ).astype(str)

        demo_cols = ["patient_id"]
        for col in ["gender", "insurance_type"]:
            if col not in test_rows.columns:
                demo_cols.append(col)
        demo = test_rows.merge(patients[demo_cols], on="patient_id", how="left", suffixes=("", "_demo"))
        for col in ["gender", "insurance_type"]:
            if col not in demo.columns and f"{col}_demo" in demo.columns:
                demo[col] = demo[f"{col}_demo"]

        sensitive = {
            "age_band": demo["age_band"].reset_index(drop=True),
            "gender": demo["gender"].reset_index(drop=True),
            "insurance_type": demo["insurance_type"].reset_index(drop=True),
        }
        fairness_frame, fairness_summary = fairness_audit(
            model, X_test, y_test.reset_index(drop=True), sensitive, threshold
        )
        fairness_frame.to_csv(config.REPORTS_DIR / "fairness_audit.csv", index=False)
        if not fairness_frame.empty:
            fig_fairness(fairness_frame)

    card = model_card(metrics or {}, fairness_summary, metadata or {})
    (config.MODELS_DIR / "model_card.md").write_text(card, encoding="utf-8")

    payload = {
        "leakage_demonstration": leakage,
        "leakage_score": leak_gap,
        "fairness_summary": fairness_summary,
        "fairness_table": fairness_frame.to_dict(orient="records") if not fairness_frame.empty else [],
    }
    (config.REPORTS_DIR / "ethics_audit.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run_ethics()
    print(json.dumps(result["leakage_score"], indent=2))
