"""Boundary effects remain distinct from their numerical uncertainty."""
import json
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_mode_check.config import CASES, OUTPUT, STRENGTH
from ngc2403_mode_check.reporting import write_json


def load_case(name):
    report = json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))
    with np.load(OUTPUT/(name+".npz")) as saved:
        values = {key: saved[key] for key in ("radius", "S", "U", "V")}
    return report, values


def compare(first, second, bounds):
    radius = np.linspace(*bounds, 4001)
    a = {key: CubicSpline(first["radius"], first[key])(radius) for key in ("S", "U", "V")}
    b = {key: CubicSpline(second["radius"], second[key])(radius) for key in ("S", "U", "V")}
    difference = {key: float(np.max(abs(a[key]-b[key]))) for key in a}
    relative = difference["S"]/max(float(np.max(abs(b["S"]))), 1e-12)
    return {"domain_kpc": bounds, "max_amplitude_difference": difference, "density_relative_to_fine_peak": relative,
            "passes": max(difference["U"], difference["V"]) < .05 and relative < .01}


def case_record(name):
    primary = name+("_bvp" if name == "contracted" else "_primary")
    coarse_report, coarse = load_case(primary)
    fine_report, fine = load_case(name+"_angular")
    settings = fine_report["diagnostics"]["settings"]
    domains = {"whole": [settings["inner_kpc"], settings["outer_kpc"]], "selected": [2., 4.5]}
    return {"primary_artifact": primary, "refined_artifact": name+"_angular",
            "linear_closure_pass": coarse_report["linear_system_converged"] and fine_report["linear_system_converged"],
            "weak_max_density_fraction": fine_report["diagnostics"]["whole_domain"]["max_density_fraction"],
            "angular_refinement": {key: compare(coarse, fine, value) for key, value in domains.items()}}


def main():
    cases = {name: case_record(name) for name in CASES}
    report = {"stellar_m2_strength": STRENGTH, "cases": cases,
              "all_angular_checks_pass": all(value["linear_closure_pass"] and all(item["passes"] for item in value["angular_refinement"].values()) for value in cases.values()),
              "scope": "Artificial weak stationary controls, with separate angular and algebraic checks. No observation fixes these finite-annulus density boundaries. New radial/source-grid checks are not inferred from a different boundary case.",
              "krylov_adjustment": "The L2 GMRES target was tightened relative to the independently checked max-density closure. A loose successful GMRES exit alone is not accepted as max-norm convergence."}
    write_json("boundary_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
