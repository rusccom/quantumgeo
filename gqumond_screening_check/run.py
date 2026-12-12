"""Reproduce the screening calculation: python -B gqumond_screening_check/run.py."""
import csv
import hashlib
import json
import platform
from pathlib import Path

from parameters import ROOT, load_parameters

import numpy as np
import scipy
from boundary_check import boundary_checks
from galaxy_response import galaxy_diagnostics
from isolated_orbits import radial_orbits
from plot_results import save_figure
from radial_origin import radial_profile
from scans import cassini_boundary, convergence, field_sensitivity, length_scan
from screened_quadrupole import prediction

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results"


def model_record():
    return json.loads((HERE / "data/model.json").read_text(encoding="utf-8"))


def caveats():
    return [
        "This is a chosen nonrelativistic GQUMOND action, not a derivation from detector thermodynamics.",
        "Fix f(u)=u/(1+u), standard nu_2 and Q(0)=0 before scanning ell; the integration constant is physical here.",
        "Uniform external Newtonian field and point Sun; Galactic field curvature is not solved self-consistently.",
        "Quoted Cassini crossings hold the raw SPARC a0 fixed; no joint parameter or ephemeris posterior.",
        "Physical radial shells are signed; positive-weight quantiles are not quantiles of net Q2.",
        "Screening changes the action source, including all Hessian terms; it is not an imposed weight on old Q2.",
        "Galaxy checks use isolated spherical Plummer models, not SPARC disk geometries or an observational likelihood.",
        "Local SPARC tables lack unique 3D gas and vertical stellar profiles needed for a full Hessian-dependent disk calculation.",
        "Radial planet checks are isolated first-order Kepler averages; the uniform-field quadrupole is evaluated separately.",
        "The mechanism can strengthen or weaken the force locally; it is not a universal multiplicative reduction.",
        "Relativistic stability, light deflection, cosmology, small stellar systems and wide binaries remain untested.",
    ]


def diagnostics(parameters):
    disk = dict(parameters, eN=parameters["eN_disk_approx"])
    galaxy = [row for length in (0.03, 0.1, 0.3, 1.0) for row in galaxy_diagnostics(length, parameters)]
    return {"convergence": convergence(parameters), "field_sensitivity": field_sensitivity(parameters),
            "disk_mapping_sensitivity": prediction(0.1, disk),
            "boundary_checks": boundary_checks(parameters), "galaxy_diagnostics": galaxy,
            "radial_orbits": radial_orbits(0.1, parameters)}


def input_hashes():
    files = [HERE / "data/model.json", ROOT / "solar_system_check/data/orbits.json",
             ROOT / "qumond_efe_check/data/sources.json"]
    files += list((ROOT / "dm_paper/data").glob("*.mrt"))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def assemble():
    parameters = load_parameters()
    radial = radial_profile(parameters)
    results = {"parameters": parameters, "model": model_record(), "radial": radial,
               "screening_scan": length_scan(parameters),
               "thresholds": [cassini_boundary(parameters, level) for level in (1, 2, 3)],
               "candidate": prediction(0.1, parameters), "caveats": caveats(),
               "input_sha256": input_hashes(), "runtime": {"python": platform.python_version(),
               "numpy": np.__version__, "scipy": scipy.__version__}}
    results.update(diagnostics(parameters))
    return results


def write_csv(name, rows):
    with (OUTPUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(results):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (OUTPUT / "results.json").write_text(text + "\n", encoding="utf-8")
    write_csv("radial_origin", results["radial"]["rows"])
    for name in ("screening_scan", "thresholds", "convergence", "field_sensitivity",
                 "boundary_checks", "galaxy_diagnostics", "radial_orbits"):
        write_csv(name, results[name])
    save_figure(results, OUTPUT)


def show(results):
    print("Physical radial origin:", json.dumps(results["radial"]["summary"], indent=2))
    print("Candidate ell=0.1 pc:", json.dumps(results["candidate"]))
    print("Conditional Cassini crossings:", json.dumps(results["thresholds"]))
    print("Galactic disk fit, relativistic dynamics and independent predictions remain open.")
    print(OUTPUT)


if __name__ == "__main__":
    result = assemble()
    save(result)
    show(result)
