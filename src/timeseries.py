"""Time-series analysis (course Sessions 18–20).

Covers the four techniques the course asks for:

* trend and seasonality decomposition,
* a 3-month rolling average,
* lag features and autocorrelation,
* stationarity via differencing and an ADF test.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from . import config, viz


def load_monthly() -> pd.DataFrame:
    df = pd.read_csv(config.SILVER_DIR / "ehr_monthly_operations_clean.csv")
    df["month_date"] = pd.to_datetime(df["month_date"])
    return df.sort_values("month_date").reset_index(drop=True)


def add_rolling_features(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    df = df.copy()
    df["readmission_rate"] = df["readmissions"] / df["admissions"]
    df[f"readmission_rate_roll{window}"] = (
        df["readmission_rate"].rolling(window, min_periods=1).mean()
    )
    df[f"admissions_roll{window}"] = df["admissions"].rolling(window, min_periods=1).mean()
    for lag in (1, 2, 3):
        df[f"readmission_rate_lag{lag}"] = df["readmission_rate"].shift(lag)
        df[f"admissions_lag{lag}"] = df["admissions"].shift(lag)
    df["month_of_year"] = df["month_date"].dt.month
    df["quarter"] = df["month_date"].dt.quarter
    return df


def decomposition(df: pd.DataFrame, period: int = 12) -> dict[str, Any]:
    """Classical additive decomposition; returns components as lists."""
    from statsmodels.tsa.seasonal import seasonal_decompose

    series = df.set_index("month_date")["readmission_rate"].asfreq("MS").interpolate()
    result = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
    return {
        "trend_strength": round(
            float(max(0, 1 - np.nanvar(result.resid) / np.nanvar(result.trend + result.resid))), 4
        ),
        "seasonal_strength": round(
            float(max(0, 1 - np.nanvar(result.resid) / np.nanvar(result.seasonal + result.resid))), 4
        ),
        "trend": [None if pd.isna(v) else round(float(v), 6) for v in result.trend],
        "seasonal": [None if pd.isna(v) else round(float(v), 6) for v in result.seasonal],
        "resid": [None if pd.isna(v) else round(float(v), 6) for v in result.resid],
    }


def stationarity_test(df: pd.DataFrame) -> dict[str, Any]:
    """Augmented Dickey–Fuller on the level and on the first difference."""
    from statsmodels.tsa.stattools import adfuller

    series = df["readmission_rate"].dropna()
    level = adfuller(series, autolag="AIC")
    diff = adfuller(series.diff().dropna(), autolag="AIC")
    return {
        "level": {
            "adf_statistic": round(float(level[0]), 4),
            "p_value": round(float(level[1]), 4),
            "stationary_at_5pct": bool(level[1] < 0.05),
        },
        "first_difference": {
            "adf_statistic": round(float(diff[0]), 4),
            "p_value": round(float(diff[1]), 4),
            "stationary_at_5pct": bool(diff[1] < 0.05),
        },
        "interpretation": (
            "If the level series is non-stationary and the differenced series is "
            "stationary, models should be fitted on differences (or with an "
            "integration term)."
        ),
    }


def autocorrelation(df: pd.DataFrame, lags: int = 12) -> dict[str, Any]:
    series = df["readmission_rate"].dropna()
    values = [round(float(series.autocorr(lag=i)), 4) for i in range(1, lags + 1)]
    return {"lags": list(range(1, lags + 1)), "autocorrelation": values}


def month_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("month_of_year")
        .agg(avg_rate=("readmission_rate", "mean"), months=("readmission_rate", "size"))
        .reset_index()
    )
    grouped["avg_rate_pct"] = (100 * grouped["avg_rate"]).round(2)
    return grouped


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_trend(df: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(df["month_date"], df["readmission_rate"] * 100, color=viz.PALETTE["grey"],
            linewidth=1.6, label="Monthly rate")
    ax.plot(df["month_date"], df["readmission_rate_roll3"] * 100, color=viz.PALETTE["blue"],
            linewidth=2.6, label="3-month rolling average")
    ax.set_ylabel("Readmission rate (%)")
    ax.set_xlabel("Month")
    ax.set_title("Readmission rate peaks each winter and drifts up slowly", loc="left")
    ax.legend(loc="upper left")
    return viz.save(fig, "12_monthly_trend.png")


def fig_seasonality(df: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt

    seasonal = month_seasonality(df)
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colours = [viz.PALETTE["red"] if m in (12, 1, 2) else viz.PALETTE["blue"]
               for m in seasonal["month_of_year"]]
    bars = ax.bar([labels[m - 1] for m in seasonal["month_of_year"]],
                  seasonal["avg_rate_pct"], color=colours, width=0.68)
    for bar, value in zip(bars, seasonal["avg_rate_pct"]):
        ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("Average readmission rate (%)")
    ax.set_title("Winter months run roughly 2 points hotter than summer", loc="left")
    ax.grid(axis="x", visible=False)
    return viz.save(fig, "13_seasonality.png")


def fig_decomposition(df: pd.DataFrame, period: int = 12) -> Any:
    import matplotlib.pyplot as plt
    from statsmodels.tsa.seasonal import seasonal_decompose

    series = df.set_index("month_date")["readmission_rate"].asfreq("MS").interpolate()
    result = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.4), sharex=True)
    for ax, values, label, colour in [
        (axes[0], series, "Observed", viz.PALETTE["dark"]),
        (axes[1], result.trend, "Trend", viz.PALETTE["blue"]),
        (axes[2], result.seasonal, "Seasonal", viz.PALETTE["orange"]),
        (axes[3], result.resid, "Residual", viz.PALETTE["grey"]),
    ]:
        ax.plot(values.index, values.values * 100 if label != "Seasonal" else values.values * 100,
                color=colour, linewidth=1.8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.35)
    axes[3].set_xlabel("Month")
    axes[0].set_title("Additive decomposition of the monthly readmission rate", loc="left")
    fig.tight_layout()
    return viz.save(fig, "14_decomposition.png")


def fig_autocorrelation(df: pd.DataFrame, lags: int = 12) -> Any:
    import matplotlib.pyplot as plt

    acf = autocorrelation(df, lags)
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.bar(acf["lags"], acf["autocorrelation"], color=viz.PALETTE["green"], width=0.55)
    ax.axhline(0, color=viz.PALETTE["dark"], linewidth=0.9)
    bound = 1.96 / np.sqrt(len(df))
    ax.axhline(bound, color=viz.PALETTE["red"], linestyle="--", linewidth=1.1)
    ax.axhline(-bound, color=viz.PALETTE["red"], linestyle="--", linewidth=1.1)
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Readmission rate is autocorrelated up to about three months", loc="left")
    return viz.save(fig, "15_autocorrelation.png")


def fig_operations(df: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    ax1.plot(df["month_date"], df["bed_occupancy_pct"], color=viz.PALETTE["purple"],
             linewidth=2.2, label="Bed occupancy (%)")
    ax1.set_ylabel("Bed occupancy (%)", color=viz.PALETTE["purple"])
    ax1.tick_params(axis="y", labelcolor=viz.PALETTE["purple"])

    ax2 = ax1.twinx()
    ax2.plot(df["month_date"], df["ed_wait_minutes"], color=viz.PALETTE["orange"],
             linewidth=2.2, label="ED wait (minutes)")
    ax2.set_ylabel("ED wait (minutes)", color=viz.PALETTE["orange"])
    ax2.tick_params(axis="y", labelcolor=viz.PALETTE["orange"])
    ax2.grid(False)

    ax1.set_xlabel("Month")
    ax1.set_title("Occupancy and ED waits move together — capacity pressure is seasonal", loc="left")
    fig.tight_layout()
    return viz.save(fig, "16_operations.png")


def run_timeseries() -> dict[str, Any]:
    df = add_rolling_features(load_monthly())
    figures = [
        fig_trend(df),
        fig_seasonality(df),
        fig_decomposition(df),
        fig_autocorrelation(df),
        fig_operations(df),
    ]
    payload = {
        "months": int(len(df)),
        "period": [str(df["month_date"].min().date()), str(df["month_date"].max().date())],
        "decomposition": decomposition(df),
        "stationarity": stationarity_test(df),
        "autocorrelation": autocorrelation(df),
        "seasonality": month_seasonality(df).to_dict(orient="records"),
        "figures": [str(p.relative_to(config.PROJECT_ROOT)) for p in figures],
    }
    (config.REPORTS_DIR / "timeseries_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    df.to_csv(config.REPORTS_DIR / "monthly_with_rolling.csv", index=False)
    return payload


if __name__ == "__main__":
    result = run_timeseries()
    print(json.dumps(
        {k: result[k] for k in ("months", "period", "stationarity")}, indent=2
    ))
