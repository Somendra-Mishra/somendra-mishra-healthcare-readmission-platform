# Meridian General — Readmission Intelligence Platform

**Course:** Data Handling, Visualization & Feature Engineering (AML001)  
**Capstone theme:** Hospital 30-day readmission prediction (synthetic data only)  
**Primary deliverable:** reproducible pipeline + dashboard + DOCX/PDF report

## What this project does

1. **Ingests a messy faculty workbook** (`data/external/CAPSTONE_DATA_PROJECT_2601060088.xlsx`) and rebuilds a trustworthy Bronze→Silver→Gold medallion, quarantining broken rows instead of silently dropping them.
2. **Generates a synthetic inpatient EHR** (no real patient data) with documented defects, multi-format exports, and leakage columns for demonstration.
3. **Cleans, validates, and profiles** data with logged actions and a 33-rule validation suite.
4. **Explores** readmission drivers with EDA, time-series decomposition/rolling/lags/ADF, and accessible figures.
5. **Engineers features** (clinical, utilisation, labs, text flags, temporal) with leakage-safe cohorting.
6. **Trains and compares models** (Logistic Regression, Random Forest, Gradient Boosting) using patient-grouped CV; PR-AUC is the headline metric.
7. **Audits ethics/leakage/fairness**, exports a model card, and builds a Plotly dashboard.
8. **Generates** `docs/Capstone_Report.docx` and `docs/Capstone_Report.pdf`.

## Quick start (Windows, Python 3.14)

```powershell
cd "C:\Users\somen\OneDrive\Documents\Default Project\meridian-readmission-platform"
python -m venv C:\Users\somen\AppData\Local\Temp\opencode\meridian-venv
C:\Users\somen\AppData\Local\Temp\opencode\meridian-venv\Scripts\activate
pip install -r requirements-core.txt
# optional: pip install -r requirements-optional.txt

python scripts/run_pipeline.py --all
pytest -q
```

## Key outputs

| Output | Path |
|---|---|
| External workbook audit | `reports/external_workbook_audit.json` |
| Validation report | `reports/validation_report.json` |
| Feature metadata | `reports/feature_metadata.json` |
| Model comparison | `reports/model_comparison.csv` |
| Model artifact | `models/readmission_pipeline_v1_seed42.joblib` |
| Model card | `models/model_card.md` |
| Dashboard | `reports/dashboard.html` |
| Capstone report | `docs/Capstone_Report.docx`, `docs/Capstone_Report.pdf` |
| Course map | `docs/COURSE_MAPPING.md` |

## Repository layout

```text
meridian-readmission-platform/
  data/external/      # provided workbook (verbatim)
  data/raw|bronze|silver|gold|processed|quarantine/
  src/                # pipeline modules
  scripts/            # orchestrator / report / utility scripts
  notebooks/          # unit notebooks (executed outputs)
  reports/figures/    # static figures
  models/             # serialized model + metadata
  docs/               # report, mapping, screenshots
  tests/              # pytest suite
```

## Data policy

- **No real patient data is used.** All EHR rows are synthetic and seeded (`SEED=42`).
- The provided workbook is treated as a synthetic extract and preserved unchanged in `data/external/`.
- Post-outcome leakage columns are present in raw data for demonstration and excluded before modeling.

## Reproduce / verify

```powershell
python scripts/run_pipeline.py --data
python scripts/run_pipeline.py --features --train
python scripts/run_pipeline.py --analysis --report
pytest -q
```

## Notes

- `ydata-profiling` is not installed on Python 3.14; the project uses a built-in inspection/profiling flow + static figures.
- PDF export uses Microsoft Word COM when available, with ReportLab fallback.
- The model is for educational prioritisation only, **not clinical diagnosis**.
