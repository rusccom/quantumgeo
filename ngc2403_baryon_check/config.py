"""Fixed inputs and provenance for the NGC2403 baryon sensitivity calculation."""
import hashlib
import json
from pathlib import Path

from gqumond_disk_check.scans import default_settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"
DATA = ROOT / "gqumond_disk_check/data"
NAME = "NGC2403"


def saved_fit():
    path = ROOT / "gqumond_disk_check/results/nuisance_fit.json"
    source = json.loads(path.read_text(encoding="utf-8"))["final"]
    galaxy = next(row for row in source["galaxies"] if row["name"] == NAME)
    return galaxy | {"a0_m_s2": source["values"][0] * 1e-10,
                    "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def grids():
    nominal = default_settings()
    fine = nominal | {"radial_count": 2401, "max_degree": 1024, "angular_count": 1536}
    return {"nominal": nominal, "fine": fine}


def source_record():
    files = ["SPARC_BulgeDiskDec_LTG.zip", "SPARC_MassModels_Lelli2016c.mrt",
             "SPARC_Lelli2016c.mrt", "NGC_2403_NA_MOM0_THINGS.FITS"]
    return {"files": {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                       for name in files}, "references": [
        {"url": "https://astroweb.cwru.edu/SPARC/", "finding":
         "Dense decomposition is uncorrected for inclination; MassModels SBdisk is corrected."},
        {"url": "https://arxiv.org/html/1606.09251", "finding":
         "Published total luminosity and Newtonian disk contribution provide independent checks."}],
        "normalization_scope": "Transfer to published face-on SBdisk or total luminosity; neither determines unique 3D deprojection.",
        "context7": "No Context7 tools are exposed in this session; official NumPy/SciPy documentation consulted."}
