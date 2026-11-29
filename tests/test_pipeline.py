import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def test_external_workbook_exists():
    assert config.EXTERNAL_WORKBOOK.exists(), "External workbook missing"


def test_cleaning_outputs_exist():
    for name in ["ehr_patients_clean.csv", "ehr_encounters_clean.csv", "ehr_labs_clean.csv", "ehr_clinical_notes_clean.csv"]:
        assert (config.SILVER_DIR / name).exists(), name


def test_validation_report_passes():
    report = json.loads((config.REPORTS_DIR / "validation_report.json").read_text())
    assert report["summary"]["overall_status"] == "PASS"
    assert report["summary"]["error_failures"] == 0


def test_feature_metadata_has_no_leakage():
    meta = json.loads((config.REPORTS_DIR / "feature_metadata.json").read_text())
    cols = set(meta["feature_columns"])
    for leak in config.LEAKAGE_COLUMNS:
        assert leak not in cols


def test_model_artifact_exists():
    assert (config.MODELS_DIR / f"readmission_pipeline_v1_seed{config.SEED}.joblib").exists()
    assert (config.MODELS_DIR / "model_metadata.json").exists()


def test_dashboard_exists():
    assert (config.REPORTS_DIR / "dashboard.html").exists()
    assert (config.REPORTS_DIR / "dashboard.html").stat().st_size > 10000
