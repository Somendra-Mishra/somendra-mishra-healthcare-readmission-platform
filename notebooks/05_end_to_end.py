"""End-to-end execution."""
from __future__ import annotations
from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.run_pipeline import main
# Run via: python notebooks/05_end_to_end.py  (or scripts/run_pipeline.py --all)
if __name__ == "__main__":
    import sys
    sys.argv = ["run_pipeline.py", "--all"]
    main()
