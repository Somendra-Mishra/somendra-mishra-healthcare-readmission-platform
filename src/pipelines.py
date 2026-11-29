"""Reusable scikit-learn pipelines (course Sessions 36–40).

A single ``ColumnTransformer`` handles numeric imputation/scaling and
categorical imputation/one-hot encoding, so the exact same preprocessing is
applied in cross-validation, in the final fit, and at inference time.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def split_feature_types(
    frame: pd.DataFrame, features: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Partition feature columns into numeric and categorical groups."""
    if features is None:
        features = [c for c in frame.columns if c not in {"readmitted_30d", "patient_id"}]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def build_preprocessor(
    numeric: list[str], categorical: list[str], scale: bool = True
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median"))
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "encode",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=5),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", Pipeline(categorical_steps), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_logistic(
    numeric: list[str],
    categorical: list[str],
    class_weight: str | dict | None = "balanced",
    C: float = 1.0,
) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical)),
            (
                "model",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    class_weight=class_weight,
                    random_state=config.RANDOM_STATE,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_random_forest(
    numeric: list[str],
    categorical: list[str],
    n_estimators: int = 300,
    max_depth: int | None = 12,
    class_weight: str | dict | None = "balanced_subsample",
) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical, scale=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=5,
                    class_weight=class_weight,
                    random_state=config.RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_gradient_boosting(
    numeric: list[str],
    categorical: list[str],
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 3,
) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical, scale=False)),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=0.9,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def make_xgboost(numeric: list[str], categorical: list[str], **kwargs: Any):
    """Optional XGBoost pipeline — skipped cleanly when not installed."""
    try:
        from xgboost import XGBClassifier
    except Exception:  # pragma: no cover
        return None
    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": config.RANDOM_STATE,
        "n_jobs": -1,
    }
    params.update(kwargs)
    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical, scale=False)),
            ("model", XGBClassifier(**params)),
        ]
    )


MODEL_REGISTRY = {
    "logistic_regression": make_logistic,
    "random_forest": make_random_forest,
    "gradient_boosting": make_gradient_boosting,
}


def available_models() -> list[str]:
    models = list(MODEL_REGISTRY)
    try:
        import xgboost  # noqa: F401

        models.append("xgboost")
    except Exception:
        pass
    return models


def build_model(name: str, numeric: list[str], categorical: list[str], **kwargs: Any):
    if name == "xgboost":
        model = make_xgboost(numeric, categorical, **kwargs)
        if model is None:
            raise ImportError("xgboost is not installed in this environment.")
        return model
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {available_models()}")
    return MODEL_REGISTRY[name](numeric, categorical, **kwargs)


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Recover post-transformation feature names from a fitted pipeline."""
    prep = pipeline.named_steps["prep"]
    try:
        return list(prep.get_feature_names_out())
    except Exception:  # pragma: no cover
        return []


def transformed_matrix(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return the preprocessed matrix for a fitted pipeline."""
    return pipeline.named_steps["prep"].transform(X)


if __name__ == "__main__":
    from .features import build_modeling_dataset

    dataset = build_modeling_dataset()
    frame = dataset["frame"]
    numeric, categorical = split_feature_types(frame)
    print(f"numeric={len(numeric)} categorical={len(categorical)}")
    model = build_model("logistic_regression", numeric, categorical)
    model.fit(frame[numeric + categorical], frame["readmitted_30d"])
    print("fitted OK; transformed shape:", transformed_matrix(model, frame[numeric + categorical]).shape)
