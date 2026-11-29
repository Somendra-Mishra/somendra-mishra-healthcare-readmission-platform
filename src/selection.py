"""Feature selection (course Sessions 35–37).

Five complementary techniques, each with its own bias, so the report can show
where they agree:

* **Variance threshold** — remove near-constant columns.
* **Correlation filter** — remove one of each highly correlated pair.
* **Mutual information** — nonlinear univariate relevance.
* **Tree importance** — multivariate, model-based.
* **Recursive feature elimination** — wrapper method on logistic regression.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    VarianceThreshold,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


def variance_filter(X: pd.DataFrame, threshold: float = 0.0) -> dict[str, Any]:
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X.fillna(0))
    kept = X.columns[selector.get_support()].tolist()
    return {
        "method": "variance_threshold",
        "threshold": threshold,
        "n_in": int(X.shape[1]),
        "n_out": len(kept),
        "dropped": sorted(set(X.columns) - set(kept)),
        "kept": kept,
    }


def correlation_filter(
    X: pd.DataFrame, threshold: float = 0.90
) -> dict[str, Any]:
    """Drop the later column of every pair correlated above ``threshold``."""
    numeric = X.select_dtypes(include="number").fillna(0)
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    kept = [c for c in numeric.columns if c not in to_drop]
    pairs = []
    for column in to_drop:
        partners = upper.index[upper[column] > threshold].tolist()
        pairs.append({"dropped": column, "correlated_with": partners})
    return {
        "method": "correlation_filter",
        "threshold": threshold,
        "n_in": int(numeric.shape[1]),
        "n_out": len(kept),
        "dropped": to_drop,
        "pairs": pairs,
        "kept": kept,
    }


def mutual_information(
    X: pd.DataFrame, y: pd.Series, top_k: int = 25
) -> dict[str, Any]:
    numeric = X.select_dtypes(include="number").fillna(0)
    scores = mutual_info_classif(numeric, y, random_state=config.RANDOM_STATE)
    frame = (
        pd.DataFrame({"feature": numeric.columns, "mutual_information": scores})
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "method": "mutual_information",
        "n_in": int(numeric.shape[1]),
        "n_out": int(min(top_k, len(frame))),
        "ranking": frame.head(top_k).round(6).to_dict(orient="records"),
        "kept": frame.head(top_k)["feature"].tolist(),
    }


def tree_importance(
    X: pd.DataFrame, y: pd.Series, top_k: int = 25
) -> dict[str, Any]:
    numeric = X.select_dtypes(include="number").fillna(0)
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(numeric, y)
    frame = (
        pd.DataFrame({"feature": numeric.columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "method": "tree_importance",
        "n_in": int(numeric.shape[1]),
        "n_out": int(min(top_k, len(frame))),
        "ranking": frame.head(top_k).round(6).to_dict(orient="records"),
        "kept": frame.head(top_k)["feature"].tolist(),
    }


def rfe_selection(
    X: pd.DataFrame, y: pd.Series, n_features: int = 20
) -> dict[str, Any]:
    numeric = X.select_dtypes(include="number").fillna(0)
    scaled = StandardScaler().fit_transform(numeric)
    estimator = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
    )
    selector = RFE(estimator, n_features_to_select=min(n_features, numeric.shape[1]), step=5)
    selector.fit(scaled, y)
    kept = numeric.columns[selector.support_].tolist()
    ranking = (
        pd.DataFrame(
            {"feature": numeric.columns, "rfe_rank": selector.ranking_}
        )
        .sort_values("rfe_rank")
        .reset_index(drop=True)
    )
    return {
        "method": "recursive_feature_elimination",
        "n_in": int(numeric.shape[1]),
        "n_out": len(kept),
        "ranking": ranking.head(n_features).to_dict(orient="records"),
        "kept": kept,
    }


def consensus(selections: list[dict[str, Any]], min_votes: int = 2) -> pd.DataFrame:
    """Vote across methods to find features every method agrees on."""
    votes: dict[str, int] = {}
    for selection in selections:
        for feature in selection.get("kept", []):
            votes[feature] = votes.get(feature, 0) + 1
    frame = (
        pd.DataFrame({"feature": list(votes), "votes": list(votes.values())})
        .sort_values(["votes", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    frame["selected"] = frame["votes"] >= min_votes
    return frame


def run_selection(
    dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if dataset is None:
        from .features import build_modeling_dataset

        dataset = build_modeling_dataset()

    X, y = dataset["X"], dataset["y"]
    # Selection is exploratory: hold out a slice so rankings are not computed
    # on the same rows used for the final fit.
    X_sample, _, y_sample, _ = train_test_split(
        X, y, train_size=0.5, stratify=y, random_state=config.RANDOM_STATE
    )

    selections = [
        variance_filter(X_sample),
        correlation_filter(X_sample),
        mutual_information(X_sample, y_sample),
        tree_importance(X_sample, y_sample),
        rfe_selection(X_sample, y_sample),
    ]

    vote_frame = consensus(selections, min_votes=3)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    vote_frame.to_csv(config.REPORTS_DIR / "feature_selection_votes.csv", index=False)

    payload = {
        "n_features_in": int(X.shape[1]),
        "methods": {s["method"]: {k: v for k, v in s.items() if k != "kept"} for s in selections},
        "consensus_selected": vote_frame[vote_frame["selected"]]["feature"].tolist(),
        "consensus_count": int(vote_frame["selected"].sum()),
    }
    (config.REPORTS_DIR / "feature_selection.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return {
        "selections": selections,
        "votes": vote_frame,
        "payload": payload,
    }


if __name__ == "__main__":
    output = run_selection()
    print(json.dumps(
        {k: output["payload"][k] for k in ("n_features_in", "consensus_count")}, indent=2
    ))
    print(output["votes"].head(20).to_string(index=False))
