"""Unit 4 — Selection, reduction, training."""
from __future__ import annotations
from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.features import build_modeling_dataset
from src.selection import run_selection
from src.reduction import run_reduction
from src.train import train_all

ds = build_modeling_dataset()
sel = run_selection(ds)
print("consensus", sel["payload"]["consensus_count"])
red = run_reduction(ds)
print("pca 95% components", red["payload"]["pca"]["components_for_95pct"])
train = train_all(ds)
print(train["comparison"][["model","test_pr_auc","test_roc_auc","test_recall"]].to_string(index=False))
