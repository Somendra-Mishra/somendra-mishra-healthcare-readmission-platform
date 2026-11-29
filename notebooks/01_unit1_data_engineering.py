"""Unit 1 — Data acquisition, inspection, cleaning, validation.

This notebook is executed by the pipeline and also runnable interactively.
It reads from the already-generated raw/silver outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.acquire import source_inventory, load_patients_multi_source
from src.inspect import inspect_dataset
from src.validate import run_validation
from src.clean import run_cleaning

# 1. Source inventory
inv = source_inventory()
print(inv.to_string(index=False))

# 2. Multi-format load
frames = load_patients_multi_source()
for name, df in frames.items():
    print(name, df.shape)

# 3. Inspection
raw = pd.read_csv(config.RAW_DIR / "patients.csv")
report = inspect_dataset(raw, "patients_raw")
print(json.dumps({k: report[k] for k in ("shape","missing_total","duplicates")}, indent=2))

# 4. Cleaning
cleaned = run_cleaning()
print("cleaning actions", cleaned["log"]["total_actions"])

# 5. Validation
val = run_validation(cleaned["frames"])
print(val.summary())
