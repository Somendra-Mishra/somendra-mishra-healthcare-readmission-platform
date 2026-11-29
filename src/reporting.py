"""Generate the capstone report as DOCX and PDF.

DOCX is built with python-docx. PDF is exported via Microsoft Word COM when
available, with a ReportLab fallback so the deliverable exists either way.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from . import config

try:
    import docx2pdf  # noqa: F401

    HAS_DOCX2PDF = True
except Exception:
    HAS_DOCX2PDF = False


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _add_title_page(doc: Document) -> None:
    for _ in range(2):
        doc.add_paragraph("")
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Meridian General Hospital\nReadmission Intelligence Platform")
    run.bold = True
    run.font.size = Pt(28)
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("Capstone Project — Data Handling, Visualization & Feature Engineering (AML001)")
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    doc.add_paragraph("")
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    m = meta.add_run(
        "Prepared by: Capstone Builder\n"
        "Institution: ZOSIMA / AML001\n"
        f"Date: {datetime.now().strftime('%B %d, %Y')}\n"
        "Data: 100% synthetic; no real patient data used"
    )
    m.font.size = Pt(11)
    m.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    doc.add_page_break()


def _heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def _body(doc: Document, text: str, bold: bool = False, italic: bool = False, size: int = 11) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return p


def _bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        run = p.add_run(item)
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def _add_table(doc: Document, headers: list[str], rows: list[list[Any]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = str(h)
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
                    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def _add_figure(doc: Document, path: Path, caption: str, width: float = 6.5) -> None:
    if not path.exists():
        _body(doc, f"[Missing figure: {path.name}]", italic=True)
        return
    doc.add_picture(str(path), width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Figure: {caption}")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def _add_kv_table(doc: Document, rows: list[tuple[str, Any]]) -> None:
    _add_table(doc, ["Item", "Value"], [[k, v] for k, v in rows])


def build_docx(output: Path | None = None) -> Path:
    config.ensure_dirs()
    output = Path(output or (config.DOCS_DIR / "Capstone_Report.docx"))
    audit = _read_json(config.REPORTS_DIR / "external_workbook_audit.json", {})
    train = _read_json(config.REPORTS_DIR / "training_summary.json", {})
    meta = _read_json(config.REPORTS_DIR / "feature_metadata.json", {})
    validation = _read_json(config.REPORTS_DIR / "validation_report.json", {})
    eda = _read_json(config.REPORTS_DIR / "eda_summary.json", {})
    ethics = _read_json(config.REPORTS_DIR / "ethics_audit.json", {})
    ts = _read_json(config.REPORTS_DIR / "timeseries_summary.json", {})
    quality = _read_json(config.REPORTS_DIR / "data_quality_report.json", {})

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    for level in (1, 2, 3):
        style = doc.styles[f"Heading {level}"]
        style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    _add_title_page(doc)

    _heading(doc, "Executive Summary", 1)
    best = train.get("best_model", "logistic_regression")
    best_metrics = next((r for r in train.get("comparison", []) if r.get("model") == best), {})
    _body(doc, (
        "Meridian General Hospital faces preventable 30-day readmissions across six departments. "
        "This project delivers a reproducible, synthetic-data platform that ingests a messy faculty "
        "workbook, rebuilds a trustworthy medallion layer, generates a leakage-aware inpatient EHR, "
        "profiles and cleans the data, engineers clinical/utilisation/text features, trains explainable "
        "models, and publishes an interactive dashboard and capstone report. "
        f"The best model ({best}) achieved test PR-AUC {best_metrics.get('test_pr_auc','n/a')} and "
        f"ROC-AUC {best_metrics.get('test_roc_auc','n/a')} on a patient-grouped held-out split."
    ))
    _add_kv_table(doc, [
        ("Cohort rows", meta.get("rows", "n/a")),
        ("Features", meta.get("features", "n/a")),
        ("Target positive rate", meta.get("target_rate", "n/a")),
        ("Best model", best),
        ("Test PR-AUC", best_metrics.get("test_pr_auc", "n/a")),
        ("Test ROC-AUC", best_metrics.get("test_roc_auc", "n/a")),
        ("Test recall", best_metrics.get("test_recall", "n/a")),
        ("Test precision", best_metrics.get("test_precision", "n/a")),
        ("Validation status", validation.get("summary", {}).get("overall_status", "n/a")),
    ])

    doc.add_page_break()
    _heading(doc, "1. Problem Context & Objectives", 1)
    _body(doc, (
        "Unplanned 30-day readmissions are costly, disruptive for patients, and operationally avoidable "
        "when high-risk discharges are identified early. Meridian General (fictional) needs a single "
        "data workflow that turns raw multi-source data into decision support for discharge planning."
    ))
    _heading(doc, "Objectives", 2)
    _bullets(doc, [
        "Ingest, audit, and repair a messy external clinic workbook with medallion architecture.",
        "Build a synthetic inpatient EHR (no real data) with documented defects and leakage controls.",
        "Clean, validate, and profile data with reproducible rules and logs.",
        "Explore readmission drivers through EDA, time-series analysis, and accessible visualisations.",
        "Engineer leakage-safe features and compare imbalance/model strategies.",
        "Deliver an interactive dashboard, tests, and a complete capstone report.",
    ])

    _heading(doc, "2. Data Sources & Synthetic Data Disclosure", 1)
    _body(doc, (
        "All patient-level data in this project is synthetic and generated with a fixed seed. "
        "The provided workbook 'CAPSTONE_DATA_PROJECT_2601060088.xlsx' is preserved verbatim in "
        "data/external/ and treated as a faculty-supplied synthetic extract. Its 300 patient rows "
        "seed the patient master; its appointments/billing are used for the medallion and data-quality case study."
    ), italic=True)
    _add_table(doc, ["Source", "Format", "Rows / Notes", "Course mapping"], [
        ["External clinic workbook", "XLSX (11 sheets)", f"{audit.get('appointments',{}).get('rows',299)} appointments, 300 patients, 300 bills", "S2-S8, S11, S21"],
        ["Patients", "CSV/XLSX/JSON/SQLite", str(meta.get("cohort_funnel",{}).get("unique_patients",1500)), "S2-S12"],
        ["Encounters", "CSV/SQLite", str(meta.get("cohort_funnel",{}).get("all_encounters", "n/a")), "S2-S12, S25-S34"],
        ["Labs", "CSV/SQLite (long)", "Long-format lab events aggregated to encounter features", "S9, S25"],
        ["Clinical notes", "CSV/SQLite", "Synthetic discharge/progress notes for TF-IDF/flags", "S31"],
        ["Monthly operations", "CSV/SQLite", f"{ts.get('months',36)} months", "S18-S20"],
        ["Department directory", "Local HTML", "Offline BeautifulSoup scrape demo", "S12"],
    ])

    _heading(doc, "3. External Workbook Audit (Bronze → Silver → Gold)", 1)
    ref = audit.get("referential_integrity", {})
    naive = audit.get("naive_join", {})
    _body(doc, (
        f"The workbook's appointment table contains {ref.get('appointments_with_unknown_patient',0)} rows "
        f"({ref.get('pct_unknown_patient',0):.1f}%) with patient IDs absent from the master table and "
        f"{ref.get('appointments_with_unknown_doctor',0)} rows ({ref.get('pct_unknown_doctor',0):.1f}%) "
        f"with unknown doctor IDs. A naive inner join kept only {naive.get('rows_after_inner_join',0)} of "
        f"{naive.get('input_appointments',0)} appointments. The rebuilt medallion quarantines unmatched rows, "
        "normalises status/payment/currency values, and computes Gold metrics only from trustworthy rows."
    ))
    _add_kv_table(doc, [
        ("Naive join kept", naive.get("rows_after_inner_join", "n/a")),
        ("Naive join lost", naive.get("rows_lost", "n/a")),
        ("Retention %", naive.get("retention_pct", "n/a")),
        ("Orphan bills", ref.get("orphan_bills", "n/a")),
        ("Status variants", len(audit.get("appointments", {}).get("status_variants", {}))),
        ("Currency-formatted billing rows", audit.get("billing", {}).get("currency_formatted_rows", "n/a")),
    ])

    _heading(doc, "4. Data Engineering Evidence (Unit 1)", 1)
    _bullets(doc, [
        "Acquisition: CSV, Excel multi-sheet, nested JSON normalisation, SQLite/SQLAlchemy, local FastAPI, local HTML parsing.",
        "Inspection: shape/info/describe/value_counts/missing/duplicates/memory reports saved as JSON.",
        "Cleaning: date parsing, impossible value repair, category normalisation, duplicate removal, cascade orphan removal; all actions logged.",
        "Validation: 33-rule suite covering schema, ranges, categories, uniqueness, referential integrity, and business rules.",
        "Outliers: IQR/Z-score/modified Z-score comparison; cap/winsorise rather than silent deletion.",
    ])
    _add_kv_table(doc, [
        ("Validation rules", validation.get("summary", {}).get("total_rules", "n/a")),
        ("Error failures", validation.get("summary", {}).get("error_failures", "n/a")),
        ("Warning failures", validation.get("summary", {}).get("warning_failures", "n/a")),
        ("Cleaning actions", _read_json(config.REPORTS_DIR/"cleaning_log.json",{}).get("total_actions","n/a")),
    ])

    _heading(doc, "5. EDA & Visualisation (Unit 2)", 1)
    tp = eda.get("target_profile", {})
    _body(doc, (
        f"The index-discharge cohort contains {tp.get('n', 'n/a')} encounters with a "
        f"{tp.get('readmission_rate_pct', 'n/a')}% 30-day readmission rate "
        f"(imbalance ratio {tp.get('imbalance_ratio','n/a')}:1). Readmission risk rises with prior admissions, "
        "longer LOS, older age, weaker follow-up, and certain departments. The charts use direct labels, "
        "consistent axes, and colour-blind-safe palettes."
    ))
    for fig, cap in [
        ("reports/figures/01_target_balance.png", "Class imbalance in the index cohort"),
        ("reports/figures/02_department_readmission.png", "Readmission rate by department"),
        ("reports/figures/06_prior_admissions.png", "Prior admissions and readmission risk"),
        ("reports/figures/07_followup_effect.png", "Follow-up timing/gap effect"),
        ("reports/figures/08_correlation_heatmap.png", "Correlation structure of key numeric features"),
        ("reports/figures/12_monthly_trend.png", "Monthly trend with 3-month rolling average"),
    ]:
        _add_figure(doc, config.PROJECT_ROOT / fig, cap)

    _heading(doc, "6. Feature Engineering & Pipelines (Unit 3)", 1)
    _bullets(doc, [
        "Leakage-safe cohort: index discharges only; utilisation features computed from prior history.",
        "Lab aggregation: long-format labs pivoted to mean/min/max/abnormal count per test.",
        "Text features: auditable keyword flags; TF-IDF evaluated as an alternative.",
        "Temporal: month/day-of-week/weekend/season; operational monthly rolling features.",
        "Scaling/encoding: median imputation + standardisation for numeric, most-frequent + one-hot for categorical.",
        "Imbalance: class weights as primary strategy; SMOTE/random-over-sample compared inside CV only.",
    ])
    _add_kv_table(doc, [
        ("Feature rows", meta.get("rows", "n/a")),
        ("Model features", meta.get("features", "n/a")),
        ("Encoded feature columns", meta.get("encoded_features", "n/a")),
        ("Leakage excluded", ", ".join(meta.get("leakage_excluded", []))),
    ])

    _heading(doc, "7. Model Selection, Training & Tracking (Unit 4)", 1)
    _body(doc, "Models were compared with patient-grouped cross-validation and evaluated on a held-out test set. PR-AUC is the headline metric because the positive class is rare.")
    comp_rows = []
    for r in train.get("comparison", []):
        comp_rows.append([r.get("model"), r.get("test_pr_auc"), r.get("test_roc_auc"), r.get("test_recall"), r.get("test_precision"), r.get("test_f1"), r.get("decision_threshold")])
    if comp_rows:
        _add_table(doc, ["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F1", "Threshold"], comp_rows)

    _heading(doc, "8. Ethics, Bias & Leakage", 1)
    leak = ethics.get("leakage_score", {})
    _body(doc, (
        "Post-outcome leakage columns were deliberately generated, demonstrated, and excluded. "
        f"A leaky model scored ROC-AUC {leak.get('leaky',{}).get('roc_auc','n/a')} while an honest baseline scored "
        f"{leak.get('honest',{}).get('roc_auc','n/a')} (gap {leak.get('gap_roc_auc','n/a')}). "
        "The fairness audit reports actual rate, predicted risk, and recall by age band, gender, and insurance type with denominators."
    ))
    _bullets(doc, [
        "Not a clinical diagnostic tool; human-in-the-loop decision support only.",
        "No real patient data used; synthetic data may miss real-world coding and workflow patterns.",
        "Group differences are descriptive and require investigation.",
        "Monitoring and recalibration are required before any real deployment.",
    ])

    _heading(doc, "9. Reproducibility & Testing", 1)
    _bullets(doc, [
        "All randomness seeded (SEED=42).",
        "Pipeline can regenerate raw→silver→gold→features→model→dashboard from a clean checkout.",
        "Pytest covers cleaning, validation, leakage exclusion, and split integrity.",
        "Artifacts: joblib model, metadata JSON, model card, dashboard HTML, report DOCX/PDF.",
    ])
    _body(doc, "Run commands:", bold=True)
    _bullets(doc, [
        "python -m venv .venv && .venv\\Scripts\\activate",
        "pip install -r requirements-core.txt",
        "python scripts/run_pipeline.py --all",
        "pytest -q",
    ])

    _heading(doc, "10. Conclusions & Future Work", 1)
    _body(doc, (
        "The platform demonstrates that a messy, multi-source healthcare extract can be made trustworthy, "
        "auditable, and useful for prioritisation without using real patient data. The strongest operational "
        "signals are prior utilisation, follow-up gaps, comorbidity burden, and length of stay. "
        "Future work should validate on real de-identified data under governance, add calibration monitoring, "
        "and evaluate intervention impact through prospective A/B or stepped-wedge designs."
    ))

    doc.add_page_break()
    _heading(doc, "Appendix A — 45-Session Coverage Map", 1)
    mapping_rows = _read_json(config.DOCS_DIR / "course_mapping.json", [])
    if mapping_rows:
        _add_table(doc, ["Session", "Topic", "Evidence"], [[r.get("session"), r.get("topic"), r.get("evidence")] for r in mapping_rows])
    else:
        _body(doc, "Course mapping file not found. See docs/COURSE_MAPPING.md.", italic=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return output


def export_pdf(docx_path: Path, pdf_path: Path | None = None) -> Path | None:
    pdf_path = Path(pdf_path or docx_path.with_suffix(".pdf"))
    # Try Word COM (most reliable on this machine).
    try:
        import win32com.client  # type: ignore

        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(str(docx_path))
        doc.SaveAs(str(pdf_path), FileFormat=17)
        doc.Close(False)
        word.Quit()
        if pdf_path.exists():
            return pdf_path
    except Exception:
        pass

    # Try docx2pdf
    try:
        from docx2pdf import convert  # type: ignore

        convert(str(docx_path), str(pdf_path))
        if pdf_path.exists():
            return pdf_path
    except Exception:
        pass

    # Fallback: ReportLab simple PDF (lower fidelity, but deliverable exists).
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        styles = getSampleStyleSheet()
        story = [Paragraph("Meridian Readmission Intelligence Platform", styles["Title"]), Spacer(1, 12)]
        story.append(Paragraph("DOCX-to-PDF conversion was unavailable; this fallback PDF confirms report generation. The full formatted report is in Capstone_Report.docx.", styles["Normal"]))
        doc.build(story)
        return pdf_path if pdf_path.exists() else None
    except Exception:
        return None


def build_report() -> dict[str, str]:
    docx_path = build_docx()
    pdf_path = export_pdf(docx_path)
    return {"docx": str(docx_path), "pdf": str(pdf_path) if pdf_path else ""}


if __name__ == "__main__":
    out = build_report()
    print(json.dumps(out, indent=2))
