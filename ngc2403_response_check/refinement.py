"""Numerical and omitted-harmonic diagnostics for the actual source response."""
import json
from pathlib import Path
import numpy as np

from ngc2403_gravity_response import load_source, solve_gravity
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import BASE, OUTPUT, SCOPE
from ngc2403_response_check.experiments import scaled_source
from ngc2403_response_check.reporting import boundary_comparison, write_json
from ngc2403_response_check.solver import solve_response
from ngc2403_response_check.validity import nonlinear_summary, response_diagnostics


def gravity_case(name):
    path = Path(__file__).resolve().parents[1]/"ngc2403_gravity_response/results/potential_arrays.npz"
    with np.load(path) as saved:
        return {key.split("/")[1]: saved[key] for key in saved.files if key.startswith(name+"/")}


def fluid(source, field, settings=BASE):
    return solve_response(make_background(source, field, settings), settings)


def fourth_mode(source, field):
    replacement = field | {"phi2_kms2": field["phi4_kms2"]}
    solved = fluid(source, replacement, BASE | {"mode": 4})
    return response_diagnostics(solved) | {"scope": "Separate forced m4 response from the same full-action field, gas perturbation gravity frozen. It is a truncation diagnostic, not a combined nonlinear solution."}


def execute():
    source = load_source()
    reference, coarse = fluid(source, gravity_case("primary")), fluid(source, gravity_case("exploratory"))
    weak_source = scaled_source(source, .05)
    with np.load(OUTPUT/"strength_0p05_potential.npz") as saved:
        weak_field = dict(saved)
    weak = fluid(weak_source, weak_field)
    changed = nonlinear_summary(np.linspace(.5, 12., 8001), weak)
    screened = fluid(source, gravity_case("screened_ell190pc"))
    return {"gravity_grid_response_change_full": boundary_comparison(reference, coarse),
            "gravity_grid_response_change_weak": boundary_comparison(weak, fluid(weak_source, solve_gravity(weak_source))),
            "nonlinear_remainder_8001_radial_samples_weak": changed,
            "forced_fourth_mode_full": fourth_mode(source, gravity_case("primary")),
            "forced_fourth_mode_weak": fourth_mode(weak_source, weak_field),
            "ell190pc_sensitivity": {"fluid": response_diagnostics(screened), "change": boundary_comparison(reference, screened)}}


def main():
    report = execute()
    write_json("refinement.json", report)
    path = OUTPUT/"response_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["scope"] = SCOPE
    write_json("response_summary.json", summary)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
