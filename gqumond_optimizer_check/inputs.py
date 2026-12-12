"""A bounded five-coordinate diagnostic around the saved three-galaxy solution."""
import hashlib
import json
from pathlib import Path

import numpy as np

from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import build_bank
from gqumond_disk_check.scans import default_settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"
ACTIVE = np.array([0, 5, 6, 7, 8])
LABELS = ("a0_in_1e10", "NGC2403_log_ml_pull", "NGC2403_distance_pull",
          "NGC2403_inclination_pull", "NGC2403_hi_pull")


def saved_input():
    path = ROOT / "gqumond_disk_check/results/nuisance_fit.json"
    result = json.loads(path.read_text(encoding="utf-8"))["final"]
    return result | {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def settings():
    nominal = default_settings()
    return {"coarse": nominal | {"radial_count": 801, "max_degree": 256, "angular_count": 512},
            "nominal": nominal}


def local_bounds(initial):
    half_width = np.array([.15, .5, .5, .2, .5])
    return initial[ACTIVE] - half_width, initial[ACTIVE] + half_width


def local_banks(reference, grid):
    banks = []
    for galaxy in reference["galaxies"]:
        angle = galaxy["parameters"]["inclination"]
        offsets = np.array([-.6, -.3, 0., .3, .6]) if galaxy["name"] == "NGC2403" else np.array([-.001, 0., .001])
        banks.append(build_bank(model_data(galaxy["name"]), grid, angle + offsets))
        print("Built local field: " + galaxy["name"], flush=True)
    return banks


def scope():
    return {"purpose": "Check local descent and original stopping interpretation; not a replacement global fit.",
            "active": dict(zip(map(str, ACTIVE), LABELS)),
            "fixed": "DDO154 and NGC3198 nuisance values, ell=0.1pc, original baryon profiles, all observation errors.",
            "bounds": "a0 +/-0.15e-10 m/s2; NGC2403 M/L,D,HI standardized coordinates +/-0.5; inclination +/-0.2 sigma=0.6deg.",
            "interpolation": "Direct Newtonian potential bank at saved inclination and +/-0.3,+/-0.6 degrees; original nonlinear action/objective reused.",
            "optimizer": "Bounded least squares; coarse budget15 and nominal budget8 objective iterations, finite steps recorded separately.",
            "verification": "Direct screened GQUMOND evaluation of original, coarse and nominal candidates on the nominal spatial grid.",
            "limits": "No covariance, posterior, confidence level, proof of local/global minimum, full 13-coordinate refit, or theory exclusion.",
            "context7": "Unavailable in this session; official SciPy least_squares documentation consulted."}
