"""Reuse the project's SPARC calibration and solar constants, with cited EFE inputs."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(ROOT))

from solar_system_check.inputs import calibrate, load_orbits


def load_inputs():
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    return {"sources": sources, "calibration": calibrate(), "orbits": load_orbits()}


def input_hashes():
    files = [DATA / "sources.json", ROOT / "solar_system_check/data/orbits.json"]
    files += list((ROOT / "dm_paper/data").glob("*.mrt"))
    files += list(DATA.glob("*.pdf"))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}
