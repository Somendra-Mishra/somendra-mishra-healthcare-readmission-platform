"""Model training, evaluation and comparison (course Sessions 38–42).

Design choices that matter for credibility:

* **Patient-grouped cross-validation** — no patient appears in both a training
  and validation fold, which a random split would allow.
* **PR-AUC is the headline metric** — with a 13% positive rate, accuracy and
  ROC-AUC both flatter a model that cannot find the high-risk patients.
* **Threshold is tuned on out-of-fold predictions**, not on the test set.
"""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, train_test_split

from . import config
from .pipelines import available_models, build_model, split_feature_types

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class ModelResult:
    name: str
    metrics: dict[str, float]
    cv_metrics: dict[str, float]
    threshold: float
    fit_seconds: float
    pipeline: Any = None
    y_test: np.ndarray | None = None
    y_score: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        return {
            "model": self.name,
            **{f"test_{k}": v for k, v in self.metrics.items()},
            **{f"cv_{k}": v for k, v in self.cv_metrics.items()},
            "decision_threshold": self.threshold,
            "fit_seconds": round(self.fit_seconds, 2),
        }


def evaluate(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def tune_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Choose the threshold that maximises F1 on out-of-fold scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return (float(thresholds[best]) if len(thresholds) else 0.5), float(f1[best])


def cross_validate_model(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = config.CV_FOLDS,
) -> dict[str, float]:
    """Patient-grouped CV returning mean metrics across folds."""
    n_groups = groups.nunique()
    splits = min(n_splits, n_groups)
    cv = GroupKFold(n_splits=splits)

    fold_rows: list[dict[str, float]] = []
    for train_idx, test_idx in cv.split(X, y, groups):
        model = clone(pipeline)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        score = model.predict_proba(X.iloc[test_idx])[:, 1]
        threshold, _ = tune_threshold(y.iloc[test_idx].to_numpy(), score)
        fold_rows.append(evaluate(y.iloc[test_idx].to_numpy(), score, threshold))

    frame = pd.DataFrame(fold_rows)
    means = frame.mean(numeric_only=True).round(4).to_dict()
    means["cv_folds"] = float(splits)
    return means


def train_all(
    dataset: dict[str, Any] | None = None,
    model_names: list[str] | None = None,
    test_size: float = config.TEST_SIZE,
    run_cv: bool = True,
) -> dict[str, Any]:
    if dataset is None:
        from .features import build_modeling_dataset

        dataset = build_modeling_dataset()

    frame = dataset["frame"]
    feature_cols = [c for c in frame.columns if c not in {"readmitted_30d", "patient_id"}]
    numeric, categorical = split_feature_types(frame, feature_cols)
    X = frame[feature_cols]
    y = frame["readmitted_30d"].astype(int)
    groups = frame["patient_id"]

    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X,
        y,
        groups,
        test_size=test_size,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    if model_names is None:
        model_names = available_models()

    results: list[ModelResult] = []
    for name in model_names:
        try:
            pipeline = build_model(name, numeric, categorical)
        except Exception as exc:
            print(f"[skip] {name}: {exc}")
            continue

        start = time.perf_counter()
        cv_metrics: dict[str, float] = {}
        if run_cv:
            cv_metrics = cross_validate_model(pipeline, X_train, y_train, g_train)
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        # Out-of-fold scores on the training set pick the threshold honestly.
        if run_cv:
            oof = cross_val_predict(
                clone(pipeline),
                X_train,
                y_train,
                groups=g_train,
                cv=GroupKFold(n_splits=min(config.CV_FOLDS, g_train.nunique())),
                method="predict_proba",
                n_jobs=1,
            )[:, 1]
            threshold, _ = tune_threshold(y_train.to_numpy(), oof)
        else:
            threshold = 0.5

        y_score = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_score >= threshold).astype(int)
        metrics = evaluate(y_test.to_numpy(), y_score, threshold)

        results.append(
            ModelResult(
                name=name,
                metrics=metrics,
                cv_metrics=cv_metrics,
                threshold=round(threshold, 3),
                fit_seconds=fit_seconds,
                pipeline=pipeline,
                y_test=y_test.to_numpy(),
                y_score=y_score,
                y_pred=y_pred,
            )
        )
        print(
            f"[{name}] PR-AUC={metrics['pr_auc']:.4f} "
            f"ROC-AUC={metrics['roc_auc']:.4f} recall={metrics['recall']:.3f} "
            f"precision={metrics['precision']:.3f} ({fit_seconds:.1f}s)"
        )

    comparison = pd.DataFrame([r.row() for r in results]).sort_values(
        "test_pr_auc", ascending=False
    )
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    best = max(results, key=lambda r: r.metrics["pr_auc"]) if results else None
    payload = {
        "test_size": test_size,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": int(len(feature_cols)),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "best_model": best.name if best else None,
        "best_pr_auc": best.metrics["pr_auc"] if best else None,
        "comparison": comparison.to_dict(orient="records"),
    }
    (config.REPORTS_DIR / "training_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return {
        "results": results,
        "comparison": comparison,
        "best": best,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric": numeric,
        "categorical": categorical,
        "summary": payload,
    }


def curve_data(result: ModelResult) -> dict[str, Any]:
    """ROC and PR curve coordinates for plotting and the dashboard."""
    y_true, y_score = result.y_test, result.y_score
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": precision.tolist(), "recall": recall.tolist()},
        "confusion": confusion_matrix(y_true, result.y_pred, labels=[0, 1]).tolist(),
    }


if __name__ == "__main__":
    output = train_all()
    print(output["comparison"].to_string(index=False))
