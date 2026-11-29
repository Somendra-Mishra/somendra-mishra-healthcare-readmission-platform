"""Unit 2 — EDA and visualisation."""
from __future__ import annotations
from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.eda import run_eda
from src.timeseries import run_timeseries

eda = run_eda()
print(json.dumps(eda["summary"]["target_profile"], indent=2))
ts = run_timeseries()
print(json.dumps({"months": ts["months"], "stationarity": ts["stationarity"]}, indent=2))
