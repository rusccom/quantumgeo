"""Rigorous variable-space Mosco-Tomita-IRIS proof and null-cone quantum circuit bridge."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for folder in ("xxz_tomography", "flatness_test"):
    target = str(ROOT / folder)
    if target not in sys.path:
        sys.path.insert(0, target)
