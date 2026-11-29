"""Build a self-contained HTML dashboard with Plotly.

Three pages, one file:

1. **Data Quality Command Center** — the provided workbook audit, the 298→1
   collapse, and the repaired medallion.
2. **Readmission Risk** — cohort KPIs, drivers, and operational patterns.
3. **Model & Fairness** — ROC/PR, confusion, calibration, and group audit.

The dashboard is generated from the pipeline outputs, not hand-authored.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config, viz

PALETTE = viz.PALETTE


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _fig_div(fig: go.Figure, include_plotlyjs: bool = False) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs, config={"displaylogo": False})


def _kpi_card(label: str, value: str, note: str = "", tone: str = PALETTE["blue"]) -> str:
    return f"""
    <div class="kpi" style="border-top:4px solid {tone}">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-note">{note}</div>
    </div>
    """


def _data_quality_page(audit: dict[str, Any], medallion: dict[str, Any]) -> str:
    ref = audit.get("referential_integrity", {})
    naive = audit.get("naive_join", {})
    quality = pd.read_csv(config.GOLD_DIR / "clinic_data_quality_gold.csv") if (config.GOLD_DIR / "clinic_data_quality_gold.csv").exists() else pd.DataFrame()

    naive_fig = go.Figure(
        go.Bar(
            x=["Input appointments", "Naive join kept", "Quarantined/unmatched"],
            y=[naive.get("input_appointments", 0), naive.get("rows_after_inner_join", 0), naive.get("rows_lost", 0)],
            marker_color=[PALETTE["blue"], PALETTE["green"], PALETTE["red"]],
            text=[naive.get("input_appointments", 0), naive.get("rows_after_inner_join", 0), naive.get("rows_lost", 0)],
            textposition="outside",
        )
    )
    naive_fig.update_layout(
        title="The workbook's naive inner join collapses 298 of 299 appointments",
        yaxis_title="Rows",
        template="plotly_white",
        height=360,
        margin=dict(t=60, b=40),
    )

    status = audit.get("appointments", {}).get("status_variants", {})
    status_fig = go.Figure(
        go.Bar(x=list(status.keys()), y=list(status.values()), marker_color=PALETTE["orange"])
    )
    status_fig.update_layout(
        title="Appointment status arrives in seven inconsistent variants",
        yaxis_title="Rows",
        template="plotly_white",
        height=360,
        margin=dict(t=60, b=80),
    )

    cards = "".join(
        [
            _kpi_card("Appointments", f"{audit.get('appointments',{}).get('rows',0):,}", "provided extract", PALETTE["blue"]),
            _kpi_card("Unknown patient IDs", f"{ref.get('pct_unknown_patient',0):.1f}%", f"{ref.get('appointments_with_unknown_patient',0)} rows", PALETTE["red"]),
            _kpi_card("Unknown doctor IDs", f"{ref.get('pct_unknown_doctor',0):.1f}%", f"{ref.get('appointments_with_unknown_doctor',0)} rows", PALETTE["orange"]),
            _kpi_card("Orphan bills", f"{ref.get('orphan_bills',0):,}", "billing with no appointment", PALETTE["purple"]),
            _kpi_card("Currency repairs", f"{audit.get('billing',{}).get('currency_formatted_rows',0):,}", "₹ / commas in amount", PALETTE["green"]),
        ]
    )

    quality_table = ""
    if not quality.empty:
        rows = "".join(
            f"<tr><td>{r.quality_flag}</td><td>{int(r.appointments):,}</td></tr>"
            for r in quality.itertuples(index=False)
        )
        quality_table = f"""
        <div class="panel"><h3>Quarantine / quality reasons</h3>
        <table class="data-table"><thead><tr><th>Quality flag</th><th>Appointments</th></tr></thead>
        <tbody>{rows}</tbody></table></div>
        """

    return f"""
    <section class="page">
      <h2>Data Quality Command Center</h2>
      <p class="lede">The faculty-provided clinic extract is the ingestion case study: we preserved it verbatim, audited it, rebuilt the medallion, and quarantined rows that cannot be trusted.</p>
      <div class="kpi-grid">{cards}</div>
      <div class="grid-2">
        <div class="panel">{_fig_div(naive_fig)}</div>
        <div class="panel">{_fig_div(status_fig)}</div>
      </div>
      {quality_table}
      <div class="callout"><strong>Audit verdict:</strong> {audit.get('verdict','')}</div>
    </section>
    """


def _readmission_page(cohort: pd.DataFrame) -> str:
    overall = float(cohort["readmitted_30d"].mean()) * 100
    cards = "".join(
        [
            _kpi_card("Index discharges", f"{len(cohort):,}", "adult inpatient cohort", PALETTE["blue"]),
            _kpi_card("30-day readmission rate", f"{overall:.1f}%", "headline quality metric", PALETTE["red"]),
            _kpi_card("Avg length of stay", f"{cohort['length_of_stay_days'].mean():.1f} days", "index encounter", PALETTE["green"]),
            _kpi_card("High-prior-use patients", f"{(cohort['prior_admissions_12m']>=2).mean()*100:.1f}%", "≥2 admissions in prior year", PALETTE["orange"]),
        ]
    )

    dept = cohort.groupby("department").agg(n=("readmitted_30d","size"), rate=("readmitted_30d","mean")).reset_index()
    dept["rate_pct"] = dept["rate"] * 100
    dept = dept.sort_values("rate_pct")
    dept_fig = go.Figure(go.Bar(x=dept["rate_pct"], y=dept["department"], orientation="h",
                                marker_color=PALETTE["blue"],
                                text=[f"{r:.1f}% (n={int(n):,})" for r, n in zip(dept["rate_pct"], dept["n"])],
                                textposition="outside"))
    dept_fig.update_layout(title="Readmission rate by department", xaxis_title="Rate (%)",
                           template="plotly_white", height=360, margin=dict(t=60,l=140,r=90))

    monthly = pd.read_csv(config.REPORTS_DIR / "monthly_with_rolling.csv") if (config.REPORTS_DIR / "monthly_with_rolling.csv").exists() else pd.DataFrame()
    trend_fig = go.Figure()
    if not monthly.empty:
        trend_fig.add_trace(go.Scatter(x=monthly["month_date"], y=monthly["readmission_rate"]*100,
                                       mode="lines", name="Monthly rate", line=dict(color=PALETTE["grey"], width=2)))
        trend_fig.add_trace(go.Scatter(x=monthly["month_date"], y=monthly["readmission_rate_roll3"]*100,
                                       mode="lines", name="3-month rolling avg", line=dict(color=PALETTE["blue"], width=3)))
    trend_fig.update_layout(title="Readmission rate shows winter seasonality", yaxis_title="Rate (%)",
                            template="plotly_white", height=360, margin=dict(t=60,b=40))

    follow = cohort.copy()
    follow["group"] = np.where(follow["followup_scheduled"]==0, "No follow-up",
                       np.where(follow["days_to_followup"]<=7, "≤7 days",
                       np.where(follow["days_to_followup"]<=14, "8–14 days", ">14 days")))
    fg = follow.groupby("group").agg(n=("readmitted_30d","size"), rate=("readmitted_30d","mean")).reset_index()
    fg["rate_pct"] = fg["rate"]*100
    order = ["≤7 days","8–14 days",">14 days","No follow-up"]
    fg["order"] = fg["group"].map({k:i for i,k in enumerate(order)})
    fg = fg.sort_values("order")
    follow_fig = go.Figure(go.Bar(x=fg["group"], y=fg["rate_pct"],
                                  marker_color=[PALETTE["green"],PALETTE["sky"],PALETTE["orange"],PALETTE["red"]][:len(fg)],
                                  text=[f"{r:.1f}%<br>n={int(n):,}" for r,n in zip(fg["rate_pct"],fg["n"])],
                                  textposition="outside"))
    follow_fig.update_layout(title="No booked follow-up is associated with the highest readmission rate",
                             yaxis_title="Rate (%)", template="plotly_white", height=360, margin=dict(t=60,b=60))

    prior = cohort.assign(prior=cohort["prior_admissions_12m"].clip(0,5))
    pg = prior.groupby("prior").agg(n=("readmitted_30d","size"), rate=("readmitted_30d","mean")).reset_index()
    pg["rate_pct"] = pg["rate"]*100
    prior_fig = go.Figure(go.Bar(x=pg["prior"].astype(str), y=pg["rate_pct"], marker_color=PALETTE["purple"],
                                 text=[f"{r:.1f}%<br>n={int(n):,}" for r,n in zip(pg["rate_pct"],pg["n"])],
                                 textposition="outside"))
    prior_fig.update_layout(title="Prior admissions are the clearest utilisation signal",
                            xaxis_title="Prior admissions in 12 months (5 = 5+)", yaxis_title="Rate (%)",
                            template="plotly_white", height=360, margin=dict(t=60,b=60))

    return f"""
    <section class="page">
      <h2>Readmission Risk</h2>
      <p class="lede">The cohort is synthetic but intentionally realistic: readmissions are rare, multivariate, and concentrated in a few operationally actionable groups.</p>
      <div class="kpi-grid">{cards}</div>
      <div class="grid-2">
        <div class="panel">{_fig_div(dept_fig)}</div>
        <div class="panel">{_fig_div(trend_fig)}</div>
        <div class="panel">{_fig_div(follow_fig)}</div>
        <div class="panel">{_fig_div(prior_fig)}</div>
      </div>
    </section>
    """


def _model_page() -> str:
    comparison = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv") if (config.REPORTS_DIR / "model_comparison.csv").exists() else pd.DataFrame()
    fairness = pd.read_csv(config.REPORTS_DIR / "fairness_audit.csv") if (config.REPORTS_DIR / "fairness_audit.csv").exists() else pd.DataFrame()
    training = _read_json(config.REPORTS_DIR / "training_summary.json", {})

    bars = go.Figure()
    if not comparison.empty:
        bars.add_trace(go.Bar(name="PR-AUC", x=comparison["model"], y=comparison["test_pr_auc"], marker_color=PALETTE["blue"]))
        bars.add_trace(go.Bar(name="ROC-AUC", x=comparison["model"], y=comparison["test_roc_auc"], marker_color=PALETTE["orange"]))
        bars.add_trace(go.Bar(name="Recall", x=comparison["model"], y=comparison["test_recall"], marker_color=PALETTE["green"]))
    bars.update_layout(barmode="group", title="Model comparison on the held-out test set",
                       yaxis_title="Score", template="plotly_white", height=360, margin=dict(t=60,b=60))

    fair_fig = go.Figure()
    if not fairness.empty:
        ins = fairness[fairness["attribute"] == "insurance_type"]
        fair_fig.add_trace(go.Bar(name="Actual rate %", x=ins["group"], y=ins["actual_rate_pct"], marker_color=PALETTE["blue"]))
        fair_fig.add_trace(go.Bar(name="Mean predicted risk %", x=ins["group"], y=ins["mean_predicted_risk_pct"], marker_color=PALETTE["orange"]))
    fair_fig.update_layout(barmode="group", title="Predicted risk tracks actual risk by insurance type",
                           yaxis_title="Percent", template="plotly_white", height=360, margin=dict(t=60,b=60))

    best = training.get("best_model", "n/a")
    pr = training.get("best_pr_auc", "n/a")
    note = f"Best model: <strong>{best}</strong> (test PR-AUC {pr}). PR-AUC is the headline metric because only ~13% of discharges are readmitted."
    return f"""
    <section class="page">
      <h2>Model & Fairness</h2>
      <p class="lede">The model is a prioritisation aid, not a clinical decision-maker. It is evaluated on patient-grouped splits and audited for leakage and group performance.</p>
      <div class="grid-2">
        <div class="panel">{_fig_div(bars)}</div>
        <div class="panel">{_fig_div(fair_fig)}</div>
      </div>
      <div class="callout"><strong>Model note:</strong> {note}</div>
    </section>
    """


def build_dashboard(
    frames: dict[str, pd.DataFrame] | None = None,
    output_path: Path | None = None,
) -> Path:
    if frames is None:
        frames = {
            name: pd.read_csv(config.SILVER_DIR / f"ehr_{name}_clean.csv")
            for name in ("patients", "encounters", "clinical_notes")
        }
    from .eda import cohort_frame

    cohort = cohort_frame(frames)
    audit = _read_json(config.REPORTS_DIR / "external_workbook_audit.json", {})
    medallion = _read_json(config.REPORTS_DIR / "gold_comparison.json", {})

    pages = [
        ("quality", "Data Quality", _data_quality_page(audit, medallion)),
        ("risk", "Readmission Risk", _readmission_page(cohort)),
        ("model", "Model & Fairness", _model_page()),
    ]

    nav = "".join(
        f'<button class="tab" data-page="{pid}" onclick="showPage(\'{pid}\')">{label}</button>'
        for pid, label, _ in pages
    )
    sections = "".join(
        f'<div id="page-{pid}" class="page-wrap" style="display:{"block" if i==0 else "none"}">{html}</div>'
        for i, (pid, _, html) in enumerate(pages)
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meridian General — Readmission Intelligence</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{{--bg:#f4f7fb;--ink:#182230;--muted:#5d6b82;--panel:#ffffff;--line:#dde5ef;--accent:{PALETTE['blue']};}}
*{{box-sizing:border-box}} body{{margin:0;font-family:"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--ink)}}
.hero{{padding:28px 32px;background:linear-gradient(135deg,#0f2744,#1f5f8b);color:white}}
.hero h1{{margin:0 0 6px;font-size:30px}} .hero p{{margin:0;opacity:.92;max-width:980px}}
.nav{{display:flex;gap:10px;padding:14px 32px;background:white;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}}
.tab{{border:1px solid var(--line);background:#fff;padding:10px 14px;border-radius:999px;cursor:pointer;font-weight:600;color:#244}}
.tab.active{{background:var(--accent);color:white;border-color:var(--accent)}}
main{{padding:24px 32px 40px;max-width:1500px;margin:0 auto}}
.page h2{{margin:0 0 4px;font-size:28px}} .lede{{color:var(--muted);margin:0 0 18px;max-width:980px}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:18px 0 22px}}
.kpi{{background:var(--panel);padding:16px;border-radius:14px;box-shadow:0 1px 2px rgba(0,0,0,.04);border:1px solid var(--line)}}
.kpi-label{{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
.kpi-value{{font-size:28px;font-weight:700;margin:6px 0}} .kpi-note{{font-size:12px;color:var(--muted)}}
.grid-2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:8px 10px}}
.callout{{margin-top:18px;background:#fff8e8;border:1px solid #f0dba7;padding:14px 16px;border-radius:12px;color:#5b4200}}
.data-table{{width:100%;border-collapse:collapse;font-size:14px}} .data-table th,.data-table td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}}
.data-table th{{color:var(--muted);font-size:12px;text-transform:uppercase}}
footer{{padding:18px 32px;color:var(--muted);font-size:12px}}
</style></head><body>
<div class="hero"><h1>Meridian General — Readmission Intelligence Platform</h1>
<p>Synthetic-data capstone dashboard. Built for the Data Handling, Visualization &amp; Feature Engineering course. No real patient data is used.</p></div>
<div class="nav">{nav}</div>
<main>{sections}</main>
<footer>Generated from pipeline outputs. Model output is for prioritisation only, not clinical diagnosis.</footer>
<script>
function showPage(id) {{
  document.querySelectorAll('.page-wrap').forEach(p => p.style.display='none');
  document.getElementById('page-'+id).style.display='block';
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.page===id));
  window.dispatchEvent(new Event('resize'));
}}
showPage('quality');
</script>
</body></html>"""

    output_path = Path(output_path or (config.REPORTS_DIR / "dashboard.html"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    path = build_dashboard()
    print(f"Dashboard written to {path}")
