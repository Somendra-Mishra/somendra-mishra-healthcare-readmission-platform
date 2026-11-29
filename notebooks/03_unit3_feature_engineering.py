"""Unit 3 — Feature engineering."""
from __future__ import annotations
from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.features import build_modeling_dataset
from src.imbalance import run_imbalance_analysis

ds = build_modeling_dataset()
print(json.dumps({k: ds["metadata"][k] for k in ("rows","features","target_rate")}, indent=2))
imb = run_imbalance_analysis(ds["X"], ds["y"])
print(json.dumps(imb["profile"], indent=2))
