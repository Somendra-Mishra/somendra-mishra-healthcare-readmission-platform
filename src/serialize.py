"""Serialize the best model with a metadata sidecar (course Sessions 37, 42).

The joblib file contains the fitted preprocessing + estimator pipeline, so
the same object can be loaded for inference without rebuilding anything.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_model(
    result,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Persist the fitted pipeline, metadata, and a model card stub."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"readmission_pipeline_v1_seed{config.SEED}.joblib"
    meta_path = config.MODELS_DIR / "model_metadata.json"

    joblib.dump(result.pipeline, model_path)

    sidecar = {
        "artifact": model_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": config.SEED,
        "model_name": result.name,
        "decision_threshold": result.threshold,
        "metrics": result.metrics,
        "cv_metrics": result.cv_metrics,
        "feature_count": int(X_test.shape[1]),
        "feature_columns": list(X_test.columns),
        "target": config.TARGET,
        "target_rate_test": round(float(y_test.mean()), 4),
        "leakage_columns_excluded": config.LEAKAGE_COLUMNS,
        "cohort_funnel": metadata.get("cohort_funnel", {}),
        "notes": (
            "This model is for educational use on synthetic data only. "
            "It is not a clinical diagnostic tool."
        ),
    }
    meta_path.write_text(json.dumps(sidecar, indent=2, default=_json_default), encoding="utf-8")
    return {"model": model_path, "metadata": meta_path}


def load_model(path: Path | None = None):
    path = Path(path or (config.MODELS_DIR / f"readmission_pipeline_v1_seed{config.SEED}.joblib"))
    return joblib.load(path)


def predict_risk(
    frame: pd.DataFrame, path: Path | None = None, threshold: float | None = None
) -> pd.DataFrame:
    model_path = Path(
        path or (config.MODELS_DIR / f"readmission_pipeline_v1_seed{config.SEED}.joblib")
    )
    meta_path = config.MODELS_DIR / "model_metadata.json"
    pipeline = joblib.load(model_path)
    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    threshold = threshold if threshold is not None else float(sidecar["decision_threshold"])
    score = pipeline.predict_proba(frame)[:, 1]
    return pd.DataFrame(
        {
            "readmission_risk": score.round(4),
            "risk_label": np.where(score >= threshold, "High risk", "Lower risk"),
        }
    )
