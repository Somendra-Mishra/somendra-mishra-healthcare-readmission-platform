"""Dimensionality reduction (course Sessions 34–35).

PCA, t-SNE and (optionally) UMAP are applied to the same scaled matrix so the
report can compare a linear projection with two neighbourhood methods.

Interpretation is deliberately cautious: a clean cluster boundary in t-SNE does
not mean the classes are separable, and t-SNE distances are not meaningful.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from . import config


def _scaled(X: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(X.fillna(0).select_dtypes(include="number"))


def run_pca(X: pd.DataFrame, n_components: int = 10) -> dict[str, Any]:
    matrix = _scaled(X)
    n_components = min(n_components, matrix.shape[1])
    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    scores = pca.fit_transform(matrix)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumulative, 0.95) + 1)

    loadings = pd.DataFrame(
        pca.components_[:3].T,
        columns=[f"PC{i + 1}" for i in range(min(3, n_components))],
        index=X.select_dtypes(include="number").columns,
    )
    top_loadings = {
        f"PC{i + 1}": loadings[f"PC{i + 1}"].abs().sort_values(ascending=False).head(8).index.tolist()
        for i in range(min(3, n_components))
    }
    return {
        "explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
        "cumulative_variance": cumulative.round(4).tolist(),
        "components_for_95pct": n_95,
        "n_features_in": int(matrix.shape[1]),
        "top_loadings": top_loadings,
        "scores": scores[:, :2].round(4).tolist(),
    }


def run_tsne(
    X: pd.DataFrame, perplexity: float = 30.0, sample_size: int = 2000
) -> dict[str, Any]:
    matrix = _scaled(X)
    if matrix.shape[0] > sample_size:
        rng = np.random.default_rng(config.SEED)
        idx = rng.choice(matrix.shape[0], size=sample_size, replace=False)
        matrix = matrix[idx]
    else:
        idx = np.arange(matrix.shape[0])

    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(5, (len(matrix) - 1) / 3)),
        random_state=config.RANDOM_STATE,
        init="pca",
        learning_rate="auto",
    )
    embedding = tsne.fit_transform(matrix)
    return {
        "sample_size": int(len(matrix)),
        "perplexity": float(tsne.perplexity),
        "kl_divergence": round(float(tsne.kl_divergence_), 4),
        "embedding": embedding.round(4).tolist(),
        "indices": idx.tolist(),
    }


def run_umap(X: pd.DataFrame, sample_size: int = 2000) -> dict[str, Any] | None:
    """Optional UMAP — returns None when umap-learn is not installed."""
    try:
        import umap
    except Exception:
        return None

    matrix = _scaled(X)
    if matrix.shape[0] > sample_size:
        rng = np.random.default_rng(config.SEED)
        idx = rng.choice(matrix.shape[0], size=sample_size, replace=False)
        matrix = matrix[idx]
    else:
        idx = np.arange(matrix.shape[0])

    reducer = umap.UMAP(
        n_components=2, random_state=config.RANDOM_STATE, n_neighbors=15, min_dist=0.1
    )
    embedding = reducer.fit_transform(matrix)
    return {
        "sample_size": int(len(matrix)),
        "embedding": embedding.round(4).tolist(),
        "indices": idx.tolist(),
        "available": True,
    }


def run_reduction(dataset: dict[str, Any] | None = None) -> dict[str, Any]:
    if dataset is None:
        from .features import build_modeling_dataset

        dataset = build_modeling_dataset()

    X, y = dataset["X"], dataset["y"]
    pca_result = run_pca(X)
    tsne_result = run_tsne(X)
    umap_result = run_umap(X)

    y_array = y.to_numpy()
    payload = {
        "pca": {k: v for k, v in pca_result.items() if k != "scores"},
        "tsne": {k: v for k, v in tsne_result.items() if k != "embedding"},
        "umap": (
            {"available": True, "sample_size": umap_result["sample_size"]}
            if umap_result
            else {"available": False, "reason": "umap-learn not installed"}
        ),
        "note": (
            "PCA explains the variance structure; t-SNE and UMAP show local "
            "neighbourhoods only. None of them proves class separability."
        ),
    }
    (config.REPORTS_DIR / "reduction_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    # Persist the 2-D embeddings with labels for the dashboard.
    np.save(config.REPORTS_DIR / "pca_scores.npy", np.array(pca_result["scores"]))
    tsne_frame = pd.DataFrame(
        np.array(tsne_result["embedding"]), columns=["tsne_x", "tsne_y"]
    )
    tsne_frame["label"] = y_array[tsne_result["indices"]]
    tsne_frame.to_csv(config.REPORTS_DIR / "tsne_embedding.csv", index=False)
    if umap_result:
        umap_frame = pd.DataFrame(
            np.array(umap_result["embedding"]), columns=["umap_x", "umap_y"]
        )
        umap_frame["label"] = y_array[umap_result["indices"]]
        umap_frame.to_csv(config.REPORTS_DIR / "umap_embedding.csv", index=False)

    return {"pca": pca_result, "tsne": tsne_result, "umap": umap_result, "payload": payload}


if __name__ == "__main__":
    output = run_reduction()
    print(json.dumps(output["payload"], indent=2)[:1500])
