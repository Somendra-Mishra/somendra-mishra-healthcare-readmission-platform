import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

rows = [
    # Unit 1
    (1, "Course intro, data science workflow, AI-ready data", "README.md; docs/Capstone_Report.docx; src/config.py"),
    (2, "Data acquisition, structured formats, CSV/Excel loading", "src/acquire.py; data/raw/*; src/ingest_external.py"),
    (3, "Databases, SQL, SQLite/SQLAlchemy", "src/generate_data.py (_write_sqlite); src/acquire.py (load_sql_table/query)"),
    (4, "APIs, JSON, web scraping, chunking", "src/acquire.py (load_json_nested/load_api/load_web_table/chunked); src/mock_api.py"),
    (5, "Pandas inspection: head/info/describe/value_counts", "src/inspect.py; reports/inspection_*.json"),
    (6, "Missing data, duplicates, type conversion, strings", "src/clean.py; reports/cleaning_log.json"),
    (7, "Data quality dimensions, validation rules, schema", "src/validate.py; reports/validation_report.json"),
    (8, "Business-rule validation, cross-field checks, integrity", "src/validate.py; src/medallion.py"),
    (9, "Data integration, joins, merging, concatenation", "src/medallion.py; src/features.py (lab/note aggregation)"),
    (10, "Outliers: IQR, Z-score, treatment", "src/outliers.py; reports/outlier_analysis.json"),
    (11, "Data lineage, provenance, reproducibility", "src/config.py (SEED); data/raw/metadata.json; reports/reproducibility_manifest.json"),
    (12, "Semi/unstructured data, JSON normalisation, scraping", "src/acquire.py; data/raw/patients_nested.json; data/raw/hospital_directory.html"),
    # Unit 2
    (13, "EDA purpose, descriptive stats, distributions", "src/eda.py; reports/eda_summary.json"),
    (14, "Univariate/bivariate/multivariate EDA, correlation", "src/eda.py; reports/figures/08_correlation_heatmap.png"),
    (15, "Visualization principles, chart choice, storytelling", "src/viz.py; reports/figures/*.png"),
    (16, "Matplotlib fundamentals, customization, export", "src/viz.py; src/eda.py; src/timeseries.py"),
    (17, "Seaborn statistical visualisation", "src/viz.py (heatmap/kdeplot/boxplot); src/eda.py"),
    (18, "Time series basics, trend/seasonality, rolling", "src/timeseries.py; reports/figures/12_monthly_trend.png"),
    (19, "Lag features, decomposition, stationarity/ADF", "src/timeseries.py; reports/timeseries_summary.json"),
    (20, "Advanced time series operations/resampling", "src/timeseries.py (monthly aggregation, rolling, lags)"),
    (21, "Ethical visualisation, misleading charts, bias", "src/ethics.py; model_card.md; report ethics section"),
    (22, "Interactive visualisation / Plotly", "src/dashboard.py; reports/dashboard.html"),
    (23, "Dashboard design principles, KPI layout", "src/dashboard.py (3-page dashboard)"),
    (24, "Data storytelling, narrative, recommendations", "reports/insights.md (generated); docs/Capstone_Report.docx"),
    # Unit 3
    (25, "Feature engineering intro, leakage, feature types", "src/features.py; src/ethics.py; tests/test_features.py"),
    (26, "Categorical encoding: one-hot/label/ordinal", "src/features.py; src/pipelines.py (OneHotEncoder)"),
    (27, "Scaling/normalisation: standard/minmax/robust", "src/pipelines.py (StandardScaler in ColumnTransformer)"),
    (28, "Transformation: log, power, Box-Cox/Yeo-Johnson", "src/outliers.py treatment plan; src/features.py numeric handling"),
    (29, "Outlier treatment for features, capping/winsorise", "src/outliers.py; reports/outlier_treatment_plan.csv"),
    (30, "Datetime and lag/rolling features", "src/features.py (temporal+utilisation); src/timeseries.py"),
    (31, "Text features: cleaning, TF-IDF, keyword flags", "src/text_features.py; src/features.py"),
    (32, "Class imbalance: class weights, over/SMOTE", "src/imbalance.py; reports/imbalance_analysis.json"),
    (33, "End-to-end feature pipeline, leakage prevention", "src/features.py; src/pipelines.py; tests/test_features.py"),
    (34, "PCA and dimensionality reduction intro", "src/reduction.py; reports/reduction_summary.json"),
    (35, "Feature selection: filter/wrapper/embedded", "src/selection.py; reports/feature_selection.json"),
    # Unit 4
    (36, "Pipelines and ColumnTransformer", "src/pipelines.py; src/train.py"),
    (37, "Model evaluation and serialisation", "src/train.py; src/serialize.py; models/*.joblib"),
    (38, "Cross-validation and tuning", "src/train.py (GroupKFold CV, threshold tuning)"),
    (39, "End-to-end ML workflow", "scripts/run_pipeline.py; src/train.py"),
    (40, "Regularisation / model complexity control", "src/pipelines.py (LogReg C, RF depth, GB params)"),
    (41, "Unsupervised / clustering / profiling perspective", "src/reduction.py (PCA/t-SNE); reports/profiling_report.html"),
    (42, "Model persistence and deployment readiness", "src/serialize.py; models/model_metadata.json; model_card.md"),
    (43, "Scalability / efficient processing", "src/acquire.py (chunked CSV); scripts/run_pipeline.py modular stages"),
    (44, "Capstone integration/review", "README.md; docs/Capstone_Report.docx; notebooks/"),
    (45, "Final presentation, ethics, impact", "docs/Capstone_Report.docx; models/model_card.md; reports/dashboard.html"),
]

mapping = [{"session": s, "topic": t, "evidence": e} for s, t, e in rows]
(ROOT / "docs" / "course_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

lines = ["# Course Mapping — AML001 (45 Sessions)", "", "This file maps each session to concrete evidence in the repository.", "", "| Session | Topic | Evidence |", "|---:|---|---|"]
for s, t, e in rows:
    lines.append(f"| {s} | {t} | `{e}` |")
(ROOT / "docs" / "COURSE_MAPPING.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} mappings")
