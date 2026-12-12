"""Resolve narrow gas directions with local physical-radius quadrature."""
import json
from time import perf_counter

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.gravity_convergence import prepare_grid
from ngc2403_evolution_check.kernel_basis_diagnostic import (
    chosen_cases, compare_directions, kernel_data, sampled_direction, worst_pair)
from ngc2403_gravity_response import load_source

STEPS = (.01, .005, .0025)
TARGET = {"phi": .001, "dphi": .005}
REPORT = OUTPUT/"local_quadrature.json"


def grid_options(step):
    return {"radial_count": 1801, "max_degree": 512, "angular_count": 768,
            "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": step}}


def evaluate(step, source, cases):
    started = perf_counter()
    options = grid_options(step)
    prepared = prepare_grid(source, options)
    radius = prepared["radius_kpc"]
    print("local", step, "nodes", len(radius), "prepared", round(perf_counter()-started, 1), flush=True)
    profiles = {}
    for name, case in cases.items():
        before = perf_counter()
        profiles[name] = sampled_direction(prepared, case, np.zeros_like(source["radius_kpc"], complex))
        print(step, name, round(perf_counter()-before, 1), "seconds", flush=True)
    return {"options": options, "actual_radial_nodes": len(radius), "seconds": perf_counter()-started,
            "profiles": profiles, "minimum_log_spacing": float(np.min(np.diff(np.log(radius))))}


def comparison_record(coarse, fine, cases):
    differences = compare_directions(fine["profiles"], cases, coarse["profiles"])
    maxima = {key: max(case["whole"][key]["max_difference_over_refined_peak"] for case in differences.values())
              for key in TARGET}
    return {"directions": differences, "maximum_relative_difference": maxima,
            "target": TARGET, "passes_targeted_directions": all(maxima[key] <= TARGET[key] for key in TARGET),
            "all_direction_operator_convergence_established": False}


def initial_report(source, cases):
    historical = json.loads((OUTPUT/"kernel_basis_validation.json").read_text(encoding="utf-8"))
    return {"status": "in_progress", "source_sha256": source["source_sha256"],
            "metadata_sha256": source["metadata_sha256"], "kernels": historical["kernels"],
            "directions": {name: {"nodes": case["nodes"], "column": case["column"], "center_kpc": case["center"]}
                           for name, case in cases.items()}, "grids": {}, "comparisons": {},
            "prespecified_targets": TARGET,
            "scope": "Identical fixed source interpolation and gravity law. Per-cell exact cubic log-radius Green integration on a locally refined physical-radius grid. Selected basis directions only; not a whole-operator certificate.",
            "historical_comparison": "kernel_basis_validation.json",
            "context7": "Not available; official SciPy CubicSpline and hyp1f1 documentation consulted."}


def run():
    source = load_source()
    kernels = {nodes: kernel_data(nodes) for nodes in (129, 257)}
    cases = chosen_cases(kernels, source)
    report = initial_report(source, cases)
    for index, step in enumerate(STEPS):
        name = str(step)
        report["grids"][name] = evaluate(step, source, cases)
        if index:
            previous = str(STEPS[index-1])
            report["comparisons"][previous+"_to_"+name] = comparison_record(report["grids"][previous], report["grids"][name], cases)
        report["worst_pair_refinement"] = worst_pair(report, kernels[257]["weight"])
        report["status"] = "completed_targeted_local_refinement" if index == len(STEPS)-1 else "in_progress"
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("local quadrature", {key: value["maximum_relative_difference"] for key, value in report["comparisons"].items()}, flush=True)


if __name__ == "__main__":
    run()
