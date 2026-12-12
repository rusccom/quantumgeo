"""Targeted cardinal-source quadrature experiment, without rebuilding kernels."""
import json
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.gravity_convergence import difference_metrics, file_hash, prepare_grid
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_gravity_response import load_source
from ngc2403_gravity_response.linear import linear_response

RADIAL_COUNTS = (1801, 3001, 6001)
REPORT = OUTPUT/"kernel_basis_validation.json"
REPRODUCTION = "ngc2403_evolution_check/kernel_basis_diagnostic.py"


def kernel_data(nodes):
    path = OUTPUT/f"kernel_n{nodes}_outer12p0.npz"
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    radius = data["radius"]
    weight = radius[1:-1]*np.exp(data["log_surface"][1:-1])*(radius[1]-radius[0])
    matrix = np.sqrt(weight)[:, None]*data["kernel"][1:-1, :]/np.sqrt(weight)[None, :]
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return data | {"weight": weight, "B": matrix, "defect": matrix-matrix.T,
                   "file_sha256": file_hash(path), "metadata": metadata,
                   "report_sha256": file_hash(path.with_suffix(".json"))}


def defect_record(kernel, source):
    radius, matrix, defect = kernel["radius"][1:-1], kernel["B"], kernel["defect"]
    row, column = np.unravel_index(np.argmax(abs(defect)), defect.shape)
    masks = (("inner_R_le4p5", radius <= 4.5), ("outer_R_ge8", radius >= 8))
    blocks = {name: float(np.linalg.norm(defect[np.ix_(mask, mask)])/np.linalg.norm(matrix[np.ix_(mask, mask)]))
              for name, mask in masks}
    matches = all(kernel["metadata"][key] == source[key] for key in ("source_sha256", "metadata_sha256"))
    if not matches:
        raise ValueError("The source or metadata differs from the saved kernel")
    return {"relative_frobenius": float(np.linalg.norm(defect)/np.linalg.norm(matrix)),
            "maximum_pair_columns": [int(row), int(column)], "maximum_pair_radii_kpc": [float(radius[row]), float(radius[column])],
            "B_pair": [float(matrix[row, column]), float(matrix[column, row])], "blocks": blocks,
            "kernel_sha256": kernel["file_sha256"], "fluid_spacing_kpc": float(radius[1]-radius[0]),
            "kernel_report_sha256": kernel["report_sha256"], "source_hashes_match": matches}


def direction_case(nodes, index, kernel, source):
    values = np.zeros(len(kernel["radius"]))
    values[index+1] = 1.
    gas = source_direction(values, {"source": source, "radius": kernel["radius"]})
    return {"nodes": nodes, "column": index, "radius": kernel["radius"], "gas": gas,
            "saved": kernel["kernel"][:, index], "center": float(kernel["radius"][index+1])}


def chosen_cases(kernels, source):
    defect = kernels[257]["defect"]
    row, column = np.unravel_index(np.argmax(abs(defect)), defect.shape)
    worst = int(np.argmax(np.linalg.norm(defect, axis=0)))
    inner = int(np.argmin(abs(kernels[257]["radius"][1:-1]-3.)))
    outer129 = int(np.argmax(np.linalg.norm(kernels[129]["defect"], axis=0)))
    specs = ((257, int(row)), (257, int(column)), (257, worst), (257, inner), (129, outer129))
    return {f"n{nodes}_column{index}": direction_case(nodes, index, kernels[nodes], source) for nodes, index in specs}


def compare_directions(profiles, cases, baseline):
    output = {}
    for name, case in cases.items():
        radius = case["radius"]
        masks = {"whole": np.ones(len(radius), bool), "selected_2_to4p5": (radius >= 2) & (radius <= 4.5)}
        output[name] = {region: {key: difference_metrics(np.asarray(baseline[name][key]), np.asarray(profiles[name][key]), radius, mask)
                                for key in ("phi", "dphi")} for region, mask in masks.items()}
    return output


def sampled_direction(prepared, case, zero):
    field = linear_response(prepared, zero, case["gas"])
    keys = (("phi", "phi2_kms2"), ("dphi", "dphi2_kms2_kpc"))
    sampled = {key: CubicSpline(prepared["radius_kpc"], field[full])(case["radius"]) for key, full in keys}
    if max(np.max(abs(value.imag)) for value in sampled.values()) > 1e-9:
        raise ValueError("Unexpected complex phase in an axisymmetric real basis response")
    return {key: value.real.tolist() for key, value in sampled.items()} | {
        "saved_column_max_difference": float(np.max(abs(sampled["phi"]-case["saved"])))}


def grid_run(count, source, cases):
    started = perf_counter()
    options = {"radial_count": count, "max_degree": 512, "angular_count": 768}
    prepared = prepare_grid(source, options)
    zero = np.zeros_like(source["radius_kpc"], complex)
    print("prepared", count, round(perf_counter()-started, 1), flush=True)
    result = {}
    for name, case in cases.items():
        before = perf_counter()
        result[name] = sampled_direction(prepared, case, zero)
        print(count, name, "saved error", result[name]["saved_column_max_difference"], "seconds", round(perf_counter()-before, 1), flush=True)
    return {"options": options, "seconds": perf_counter()-started, "profiles": result,
            "radial_spacing_at12_kpc": float(12*np.expm1(np.log(300/1e-6)/(count-1)))}


def initial_report(source, kernels, cases):
    directions = {name: {"fluid_nodes": case["nodes"], "column": case["column"], "center_radius_kpc": case["center"],
                         "receiver_radius_kpc": case["radius"].tolist()} for name, case in cases.items()}
    return {"status": "in_progress", "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            "metric": "W_i=R_i*SigmaHI0_i*dR; B_ij=sqrt(W_i)*J_ij/sqrt(W_j). Interior receiver rows match all interior source columns.",
            "interpretation": "Targeted cardinal-direction quadrature only; no whole-operator convergence or energy theorem. Midplane and finite-height projections differ; collocation with lumped weights is not Galerkin.",
            "kernels": {str(nodes): defect_record(kernel, source) for nodes, kernel in kernels.items()},
            "directions": directions, "grids": {}, "comparisons": {}, "source_table_spacing_kpc": .025,
            "snapshot_gravity_comparison_file": "gravity_convergence.json", "reproduction_script": REPRODUCTION,
            "reproduction_script_saved_after_calculation": False}


def worst_pair(report, weight):
    row, column = report["kernels"]["257"]["maximum_pair_columns"]
    output = {}
    for grid, data in report["grids"].items():
        first = np.asarray(data["profiles"][f"n257_column{row}"]["phi"])
        second = np.asarray(data["profiles"][f"n257_column{column}"]["phi"])
        bij, bji = float(np.sqrt(weight[row]/weight[column])*second[row+1]), float(np.sqrt(weight[column]/weight[row])*first[column+1])
        output[grid] = {"B_ij": bij, "B_ji": bji, "difference": bij-bji,
                        "relative_to_largest_entry": abs(bij-bji)/max(abs(bij), abs(bji))}
    return output


def relative_range(report, comparison, field):
    chosen = [name for name, case in report["directions"].items() if case["fluid_nodes"] == 257 and case["center_radius_kpc"] > 8]
    values = [report["comparisons"][comparison][name]["whole"][field]["max_difference_over_refined_peak"] for name in chosen]
    return min(values), max(values)


def findings(report):
    low, high = relative_range(report, "1801_to_6001", "phi")
    plow, phigh = relative_range(report, "3001_to_6001", "phi")
    dlow, dhigh = relative_range(report, "3001_to_6001", "dphi")
    exact = max(case["saved_column_max_difference"] for case in report["grids"]["1801"]["profiles"].values())
    return {"runtime_saved_column_max_difference": exact,
            "confirmed_issue": f"Outer 257 cardinal-source potential differences, 1801 to 6001: {low:.6g} to {high:.6g} times the refined peak.",
            "remaining_error": f"3001 to 6001: potential {100*plow:.6g} to {100*phigh:.6g} percent; analytic radial derivative {100*dlow:.6g} to {100*dhigh:.6g} percent. No claim that 6001 is converged.",
            "resolved_snapshot_distinction": "Small errors for the six smooth saved snapshots do not certify all-direction kernel or integrated trajectory accuracy.",
            "adjoint_caveat": "Two source interpolations and collocation with lumped W need not be exactly self-adjoint; midplane and finite-height projections are not conjugate. Asymmetry alone does not prove a physical action error.",
            "next_requirement": "Resolve the narrowest retained radial source scales and verify basis and oscillatory directions; no radial count is certified here.",
            "scope": "No kernel rebuild, symmetrization, physical filtering, new time evolution or energy theorem. Source interpolation, heights and gravity law are unchanged."}


def update_report(report, count, cases):
    profiles = report["grids"][str(count)]["profiles"]
    if count != 1801:
        report["comparisons"][f"1801_to_{count}"] = compare_directions(profiles, cases, report["grids"]["1801"]["profiles"])
    if count == 6001:
        report["comparisons"]["3001_to_6001"] = compare_directions(profiles, cases, report["grids"]["3001"]["profiles"])
        report["findings"] = findings(report)
        report["status"] = "completed_targeted_direction_comparison"
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def run():
    source = load_source()
    kernels = {nodes: kernel_data(nodes) for nodes in (129, 257)}
    cases = chosen_cases(kernels, source)
    report = initial_report(source, kernels, cases)
    for count in RADIAL_COUNTS:
        report["grids"][str(count)] = grid_run(count, source, cases)
        report["worst_pair_refinement"] = worst_pair(report, kernels[257]["weight"])
        update_report(report, count, cases)
    print("kernel_basis_validation completed", flush=True)


if __name__ == "__main__":
    run()
