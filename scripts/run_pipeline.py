"""End-to-end pipeline orchestrator.

Runs the full build in order:
1. ingest external workbook
2. rebuild medallion
3. generate synthetic EHR
4. clean / validate / outliers
5. features / selection / reduction
6. train / serialize
7. EDA / timeseries / ethics / dashboard
8. report export

Usage:
    python scripts/run_pipeline.py --all
    python scripts/run_pipeline.py --data --train --report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.clean import run_cleaning  # noqa: E402
from src.dashboard import build_dashboard  # noqa: E402
from src.eda import run_eda  # noqa: E402
from src.ethics import run_ethics  # noqa: E402
from src.features import build_modeling_dataset  # noqa: E402
from src.generate_data import generate  # noqa: E402
from src.ingest_external import ingest_external_workbook  # noqa: E402
from src.medallion import run_medallion  # noqa: E402
from src.outliers import run_outlier_analysis  # noqa: E402
from src.reduction import run_reduction  # noqa: E402
from src.selection import run_selection  # noqa: E402
from src.serialize import save_model  # noqa: E402
from src.timeseries import run_timeseries  # noqa: E402
from src.train import train_all  # noqa: E402
from src.validate import run_validation  # noqa: E402


def step(name: str):
    print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")


def run_data() -> dict:
    step("1/8  External workbook ingest")
    audit = ingest_external_workbook()
    step("2/8  Medallion rebuild")
    med = run_medallion()
    step("3/8  Synthetic EHR generation")
    meta = generate()
    step("4/8  Cleaning, validation, outliers")
    cleaned = run_cleaning()
    validation = run_validation(cleaned["frames"])
    outliers = run_outlier_analysis(cleaned["frames"])
    return {"audit": audit, "medallion": med, "meta": meta, "validation": validation.summary(), "outliers": len(outliers.get("method_comparison", []))}


def run_features() -> dict:
    step("5/8  Feature engineering + selection + reduction")
    dataset = build_modeling_dataset()
    selection = run_selection(dataset)
    reduction = run_reduction(dataset)
    return {"dataset": dataset, "selection": selection, "reduction": reduction}


def run_train(dataset: dict | None = None) -> dict:
    step("6/8  Training + serialization")
    if dataset is None:
        dataset = build_modeling_dataset()
    training = train_all(dataset)
    best = training["best"]
    save_model(best, training["X_test"], training["y_test"], dataset["metadata"])
    ethics = run_ethics(
        model=best.pipeline,
        X_test=training["X_test"],
        y_test=training["y_test"],
        threshold=best.threshold,
        metrics=best.metrics,
        metadata=dataset["metadata"],
    )
    return {"training": training, "ethics": ethics}


def run_analysis(dataset: dict | None = None) -> dict:
    step("7/8  EDA + time series + dashboard")
    eda = run_eda()
    ts = run_timeseries()
    dash = build_dashboard()
    return {"eda": eda["summary"]["target_profile"], "timeseries_months": ts["months"], "dashboard": str(dash)}


def run_report() -> dict:
    step("8/8  Report export")
    from src.reporting import build_report

    outputs = build_report()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Meridian Readmission pipeline")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--analysis", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    if args.all or not any([args.data, args.features, args.train, args.analysis, args.report]):
        args.data = args.features = args.train = args.analysis = args.report = True

    config.ensure_dirs()
    summary: dict[str, object] = {}

    if args.data:
        summary["data"] = run_data()
    dataset = None
    if args.features or args.train:
        dataset_result = run_features()
        dataset = dataset_result["dataset"]
        summary["features"] = {
            "rows": dataset["metadata"]["rows"],
            "features": dataset["metadata"]["features"],
        }
    if args.train:
        summary["train"] = {
            "best": run_train(dataset)["training"]["best"].name,
        }
    if args.analysis:
        summary["analysis"] = run_analysis(dataset)
    if args.report:
        summary["report"] = run_report()

    out = config.REPORTS_DIR / "pipeline_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nPipeline complete. Summary -> {out}")


if __name__ == "__main__":
    main()
