"""Persist every angular-resolution solve before interpreting its physics."""
import hashlib
import json
import sys
import numpy as np

from ngc2403_gravity_response import load_source
from ngc2403_gravity_response.inputs import SOURCE
from ngc2403_response_check.config import BASE, OUTPUT
from ngc2403_response_check.coupling import solve_coupling
from ngc2403_response_check.experiments import scaled_source
from ngc2403_response_check.reporting import save_solution, write_json

GRIDS = {"l128": {"radial_count": 1801, "max_degree": 128, "angular_count": 192},
         "l192": {"radial_count": 1801, "max_degree": 192, "angular_count": 384},
         "l320": {"radial_count": 1801, "max_degree": 320, "angular_count": 512},
         "l512": {"radial_count": 1801, "max_degree": 512, "angular_count": 768},
         "l768": {"radial_count": 1801, "max_degree": 768, "angular_count": 1024},
         "r3001": {"radial_count": 3001, "max_degree": 512, "angular_count": 768}}


def serializable(result):
    omitted = {"gas2", "solved", "linear_field", "workspace"}
    return {key: value for key, value in result.items() if key not in omitted}


def save_candidate(name, result, source):
    if "gas2" not in result:
        return
    keys = ("radius_kpc", "g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc")
    arrays = {"radius_kpc": source["radius_kpc"], "gas2": result["gas2"],
              "star2": source["star_surface2_msun_pc2"], "candidate_vector": result["workspace"]["candidate"]}
    arrays.update({"linear_"+key: result["linear_field"][key] for key in keys})
    np.savez_compressed(OUTPUT/(name+"_candidate.npz"), **arrays)
    save_solution(name, result["solved"])


def run_grid(name):
    source = scaled_source(load_source(), .05)
    options = {"gravity": GRIDS[name], "relative_tolerance": 1e-5, "restart": 60, "cycles": 2, "seconds": 600.}
    print("Solving analytic gas-gravity operator", name, flush=True)
    result = solve_coupling(source, BASE, options)
    report = serializable(result) | {"stellar_m2_strength": .05, "series_case": name,
                                     "source_sha256": hashlib.sha256((SOURCE/"source_profiles.csv").read_bytes()).hexdigest()}
    write_json("analytic_coupling_"+name+".json", report)
    save_candidate("analytic_coupling_"+name, result, source)
    print(json.dumps({"case": name, "reason": report["reason"], "linear": report["linear_system_converged"],
                      "seconds": report["runtime_seconds"], "diagnostics": report.get("diagnostics")}), flush=True)
    return result


if __name__ == "__main__":
    run_grid(sys.argv[1])
