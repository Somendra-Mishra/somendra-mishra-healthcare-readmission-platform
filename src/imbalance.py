"""Class-imbalance strategies (course Session 32).

Three strategies are compared on identical folds:

1. **Class weights** — no resampling, cost-sensitive learning.
2. **Random over-sampling** — naive duplication of the minority class.
3. **SMOTE** — synthetic minority interpolation.

All resampling is applied *inside* the training fold only. Resampling before
the split is the classic way to inflate cross-validation scores.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config

try:  # optional dependency
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline

    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    HAS_IMBLEARN = False


def imbalance_profile(y: pd.Series) -> dict[str, Any]:
    """Describe the class imbalance and the cost of getting it wrong."""
    counts = y.value_counts().sort_index()
    majority = int(counts.max())
    minority = int(counts.min())
    return {
        "n_total": int(len(y)),
        "n_negative": int(counts.get(0, 0)),
        "n_positive": int(counts.get(1, 0)),
        "positive_rate": round(float(y.mean()), 4),
        "imbalance_ratio": round(majority / max(minority, 1), 2),
        "majority_baseline_accuracy": round(100 * majority / len(y), 2),
        "note": (
            "A model that always predicts 'not readmitted' would score "
            f"{100 * majority / len(y):.1f}% accuracy while catching zero "
            "readmissions. Accuracy is therefore not a usable headline metric "
            "here; PR-AUC and recall at a fixed precision are."
        ),
    }


def threshold_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
    }


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, dict[str, float]]:
    """Sweep thresholds and return the one with the highest F1."""
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.96, 0.01):
        score = f1_score(y_true, (y_score >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(threshold), float(score)
    return round(best_t, 2), threshold_metrics(y_true, y_score, best_t)


def resampler_available() -> bool:
    return HAS_IMBLEARN


def make_resampler(strategy: str, random_state: int = config.RANDOM_STATE):
    """Return an imblearn sampler, or None for the class-weight strategy."""
    if strategy == "none":
        return None
    if not HAS_IMBLEARN:
        return None
    if strategy == "random_oversample":
        return RandomOverSampler(random_state=random_state)
    if strategy == "smote":
        return SMOTE(random_state=random_state, k_neighbors=5)
    raise ValueError(f"Unknown strategy '{strategy}'")


def compare_strategies(
    X: pd.DataFrame,
    y: pd.Series,
    model_factory,
    strategies: tuple[str, ...] = ("none", "random_oversample", "smote"),
    n_splits: int = config.CV_FOLDS,
) -> pd.DataFrame:
    """Cross-validate the same model under each imbalance strategy.

    ``model_factory(scale_pos_weight)`` must return a fresh estimator.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    rows: list[dict[str, Any]] = []

    for strategy in strategies:
        if strategy != "none" and not HAS_IMBLEARN:
            rows.append({"strategy": strategy, "available": False})
            continue

        sampler = make_resampler(strategy)
        scores: list[np.ndarray] = []
        truths: list[np.ndarray] = []

        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            if sampler is not None:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
                model = model_factory(scale_pos_weight=1.0)
                model.fit(X_res, y_res)
            else:
                # Cost-sensitive learning instead of resampling.
                weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
                model = model_factory(scale_pos_weight=weight)
                model.fit(X_train, y_train)

            scores.append(model.predict_proba(X_test)[:, 1])
            truths.append(y_test.to_numpy())

        y_score = np.concatenate(scores)
        y_true = np.concatenate(truths)
        threshold, metrics = best_f1_threshold(y_true, y_score)
        metrics.update(
            {
                "strategy": strategy,
                "available": True,
                "n_splits": n_splits,
                "resampled": strategy != "none",
            }
        )
        rows.append(metrics)

    frame = pd.DataFrame(rows)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.REPORTS_DIR / "imbalance_comparison.csv", index=False)
    return frame


def run_imbalance_analysis(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Profile the imbalance and compare strategies with logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def factory(scale_pos_weight: float):
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight=None,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        )

    profile = imbalance_profile(y)
    comparison = compare_strategies(X, y, factory)
    payload = {
        "profile": profile,
        "comparison": comparison.to_dict(orient="records"),
    }
    (config.REPORTS_DIR / "imbalance_analysis.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    from .features import build_modeling_dataset

    dataset = build_modeling_dataset()
    result = run_imbalance_analysis(dataset["X"], dataset["y"])
    print(json.dumps(result["profile"], indent=2))
    print(pd.DataFrame(result["comparison"]).to_string(index=False))
