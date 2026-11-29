"""Shared plotting helpers with one consistent visual language.

Every figure in the report and dashboard uses these settings so colours,
fonts, and accessibility choices stay consistent. Colour is never the only
channel: figures also use position, annotation, and direct labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering for report generation

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config

# Colour-blind-safe qualitative palette (Okabe–Ito).
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#999999",
    "dark": "#1F2A37",
}
SEQUENCE = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"],
            PALETTE["purple"], PALETTE["sky"]]

DPI = 160
FIGSIZE = (9, 5.2)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": PALETTE["dark"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "legend.frameon": False,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
        }
    )


setup_style()


def save(fig: plt.Figure, filename: str, subdir: str = "figures") -> Path:
    """Save a figure into reports/<subdir>/ and close it."""
    directory = config.REPORTS_DIR / subdir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def annotate_bars(ax, values, fmt: str = "{:.1f}", offset: float = 0.01) -> None:
    """Direct-label bars so the chart is readable without a legend."""
    span = max(abs(np.nanmax(values)) if len(values) else 1, 1e-9)
    for patch, value in zip(ax.patches, values):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        ax.annotate(
            fmt.format(value),
            (patch.get_x() + patch.get_width() / 2, patch.get_height() + span * offset),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=PALETTE["dark"],
        )


def bar_with_rate(
    frame: pd.DataFrame,
    category: str,
    rate: str,
    count: str,
    title: str,
    xlabel: str,
    filename: str,
    highlight: str | None = None,
) -> Path:
    """Horizontal bar chart with the rate and the denominator on each bar."""
    data = frame.sort_values(rate)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colours = [
        PALETTE["red"] if highlight and c == highlight else PALETTE["blue"]
        for c in data[category]
    ]
    bars = ax.barh(data[category], data[rate], color=colours, height=0.62)
    for bar, (_, row) in zip(bars, data.iterrows()):
        ax.annotate(
            f"{row[rate]:.1f}%  (n={int(row[count]):,})",
            (bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2),
            va="center",
            fontsize=9,
            color=PALETTE["dark"],
        )
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, data[rate].max() * 1.32)
    ax.grid(axis="y", visible=False)
    return save(fig, filename)


def grouped_rate_plot(
    frame: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.lineplot(
        data=frame, x=x, y=y, hue=hue, marker="o", ax=ax, palette=SEQUENCE, linewidth=2
    )
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title=None, loc="upper left")
    return save(fig, filename)


def correlation_heatmap(
    corr: pd.DataFrame, title: str, filename: str, mask_upper: bool = True
) -> Path:
    mask = np.triu(np.ones_like(corr, dtype=bool)) if mask_upper else None
    size = max(7, 0.34 * len(corr.columns) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"shrink": 0.62, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title(title, loc="left", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    return save(fig, filename)


def distribution_plot(
    frame: pd.DataFrame,
    column: str,
    target: str,
    title: str,
    xlabel: str,
    filename: str,
    clip_quantile: float = 0.99,
) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    upper = frame[column].quantile(clip_quantile)
    data = frame[frame[column] <= upper]
    for label, colour, name in [
        (0, PALETTE["blue"], "Not readmitted"),
        (1, PALETTE["red"], "Readmitted within 30 days"),
    ]:
        sns.kdeplot(
            data=data[data[target] == label],
            x=column,
            fill=True,
            alpha=0.35,
            color=colour,
            label=name,
            linewidth=2,
            ax=ax,
            common_norm=False,
        )
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend()
    return save(fig, filename)


def missingness_plot(frame: pd.DataFrame, title: str, filename: str, top: int = 20) -> Path:
    missing = (
        frame.isna().mean().mul(100).sort_values(ascending=False).head(top)
    )
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=13)
        ax.axis("off")
    else:
        bars = ax.barh(missing.index[::-1], missing.values[::-1], color=PALETTE["orange"])
        ax.set_xlabel("% of rows missing")
        for bar, value in zip(bars, missing.values[::-1]):
            ax.annotate(
                f"{value:.1f}%",
                (bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2),
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, missing.max() * 1.25)
        ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    return save(fig, filename)


def roc_pr_figure(
    curves: dict[str, Any], model_name: str, filename: str
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    ax = axes[0]
    ax.plot(curves["roc"]["fpr"], curves["roc"]["tpr"], color=PALETTE["blue"], linewidth=2.2)
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["grey"], linewidth=1.2, label="No skill")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve", loc="left")
    ax.legend(loc="lower right")

    ax = axes[1]
    ax.plot(curves["pr"]["recall"], curves["pr"]["precision"], color=PALETTE["green"], linewidth=2.2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve", loc="left")
    ax.set_ylim(0, 1.02)

    fig.suptitle(f"{model_name} — discrimination on the held-out test set", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return save(fig, filename)


def confusion_figure(matrix: list[list[int]], model_name: str, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        np.array(matrix),
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted: no", "Predicted: yes"],
        yticklabels=["Actual: no", "Actual: yes"],
        ax=ax,
    )
    ax.set_title(f"{model_name} — confusion matrix at tuned threshold", loc="left")
    return save(fig, filename)
