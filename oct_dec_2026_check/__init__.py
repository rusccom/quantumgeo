"""Verification of Oct-Dec 2026 mathematical theorems on the TestQuantum program."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for folder in ("xxz_tomography", "flatness_test", "dm_paper/code"):
    target = str(ROOT / folder)
    if target not in sys.path:
        sys.path.insert(0, target)
