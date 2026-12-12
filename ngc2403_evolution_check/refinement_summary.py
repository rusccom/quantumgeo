"""Strict fluid refinement on a fine kernel and its nested source restriction."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record
from ngc2403_evolution_check.dynamics import SCHEME, evolution_operator, unpack_state, validate_operator
from ngc2403_evolution_check.kernel_restriction import transfer_matrix
from ngc2403_evolution_check.quadrature_summary import (
    HORIZONS, load_arrays, read_json, validate_comparison_inputs, validate_evolution_record)
from ngc2403_evolution_check.run import PATTERNS, load_kernel


def same_settings(first, second):
    a = {key: value for key, value in first.items() if key != "nodes"}
    b = {key: value for key, value in second.items() if key != "nodes"}
    if a != b:
        raise ValueError("Only fluid node count may change in this comparison")


def validate_kernel_pair(coarse, fine):
    a, b = coarse["report"], fine["report"]
    same_settings(a["settings"], b["settings"])
    keys = ("source_sha256", "metadata_sha256", "derived_source_sha256", "gravity")
    if any(a[key] != b[key] for key in keys):
        raise ValueError("Fluid refinement requires identical source arrays and gravity parameters")
    if a["derived_from"] != fine["name"] or a["parent_npz_sha256"] != b["arrays_sha256"]:
        raise ValueError("Coarse kernel is not the restriction of this exact fine kernel")
    if not all(a["nested_transfer"][key]["passes"] for key in ("source_mapping", "direct_columns")):
        raise ValueError("Saved natural-cubic restriction checks have not passed")
    if a["settings"]["nodes"] >= b["settings"]["nodes"]:
        raise ValueError("Coarse and fine kernels must be ordered by increasing node count")


def restriction_identity(coarse, fine):
    a, b = coarse["arrays"], fine["arrays"]
    indices, transfer = transfer_matrix(b["radius"], len(a["radius"]))
    if set(a) != set(b) or any(not np.array_equal(a[key], b[key][indices]) for key in a if key != "kernel"):
        raise ValueError("Restricted background arrays are not exact fine-grid samples")
    expected = b["kernel"][indices]@transfer
    scale = max(float(np.max(abs(expected))), 1e-30)
    error = float(np.max(abs(a["kernel"]-expected))/scale)
    if error > 1e-12:
        raise ValueError("Kernel no longer satisfies the saved nested linear-map identity")
    return indices, {"relative_matrix_transfer_residual": error, "background_samples_exact": True,
                     "identity": "K_coarse=receiver_restriction @ K_fine @ natural_cubic_source_transfer",
                     "scope": "This identity applies to the gravity map only. Each fluid derivative, divergence and evolution operator is rebuilt on its own radial grid."}


def load_pair(coarse_name, fine_name):
    pair = []
    for name in (coarse_name, fine_name):
        arrays, report = load_kernel(name)
        pair.append({"name": name, "arrays": arrays, "report": report})
    validate_kernel_pair(*pair)
    indices, identity = restriction_identity(*pair)
    return {"coarse": pair[0], "fine": pair[1], "shared_indices": indices, "identity": identity}


def case_name(kernel, pattern):
    return kernel["name"].replace("kernel", "evolution")+"_"+pattern+"_sbp42"


def load_case(kernel, pattern):
    name = case_name(kernel, pattern)
    arrays, report = load_arrays(name), read_json(name)
    validate_evolution_record(name, arrays, report, SCHEME)
    if report["kernel"] != kernel["name"] or report["pattern_kms_kpc"] != PATTERNS[pattern]:
        raise ValueError("Trajectory filename disagrees with its kernel or pattern")
    work = evolution_operator(kernel["arrays"], report["settings"], report["pattern_kms_kpc"])
    validate_operator(report, work)
    if not np.all(np.any(np.isclose(arrays["time_myr"][:, None], HORIZONS, rtol=0., atol=1e-10), axis=0)):
        raise ValueError("Every declared time horizon must occur in the saved trajectory")
    radius = arrays["radius"]
    trajectory = radius, arrays["time_myr"], unpack_state(arrays["states"], len(radius))
    metadata = {key: report[key] for key in ("arrays_sha256", "kernel_npz_sha256", "fluid_scheme",
                "fluid_operator_sha256", "settings", "pattern_kms_kpc", "step_myr", "time_step_refinement")}
    return {"name": name, "trajectory": trajectory, "metadata": metadata}


def load_cases(pair, pattern):
    coarse, fine = [load_case(pair[key], pattern) for key in ("coarse", "fine")]
    validate_comparison_inputs(coarse["name"], fine["name"], True)
    same_settings(coarse["metadata"]["settings"], fine["metadata"]["settings"])
    if coarse["metadata"]["step_myr"] != fine["metadata"]["step_myr"]:
        raise ValueError("Fluid refinement must use the same primary time step")
    if not np.array_equal(coarse["trajectory"][1], fine["trajectory"][1]):
        raise ValueError("Fluid refinement requires exactly shared saved times")
    return coarse, fine


def standard_regions(radius):
    return {"whole_domain": [float(radius[0]), float(radius[-1])], "selected_region": [2., 4.5]}


def localized_regions(radius):
    inner, outer = float(radius[0]), float(radius[-1])
    if outer-inner <= 1.:
        raise ValueError("Boundary localization requires a domain wider than 1 kpc")
    return {"inner_boundary_0p5kpc": [inner, inner+.5], "outer_boundary_0p5kpc": [outer-.5, outer],
            "interior_excluding_0p5kpc_edges": [inner+.5, outer-.5]}


def shared_comparison(first, second, indices, bounds):
    radius, times, coarse = first
    fine_radius, _, fine = second
    if not np.array_equal(radius, fine_radius[indices]):
        raise ValueError("Exact shared-node comparison requires identical radius coordinates")
    mask = (radius >= bounds[0]) & (radius <= bounds[1])
    if not np.any(mask):
        raise ValueError("The selected region contains no shared radial nodes")
    errors = {key: abs(coarse[key][:, mask]-fine[key][:, indices][:, mask]) for key in coarse}
    peaks = {key: np.max(abs(fine[key][:, indices][:, mask]), axis=1) for key in fine}
    return {"time": times, "radius": radius[mask], "absolute_errors": errors, "peak": peaks,
            "difference": {key: np.max(value, axis=1) for key, value in errors.items()}}


def peak_location(comparison, component, until):
    mask = comparison["time"] <= until
    values = comparison["absolute_errors"][component][mask]
    time, radius = np.unravel_index(np.argmax(values), values.shape)
    return {"radius_kpc": float(comparison["radius"][radius]),
            "time_myr": float(comparison["time"][mask][time]), "absolute_difference": float(values[time, radius])}


def shared_horizons(comparison):
    return [horizon_record(comparison, until) | {"maximum_locations": {
        key: peak_location(comparison, key, until) for key in ("U", "V", "S")},
        "shared_radial_nodes": len(comparison["radius"])} for until in HORIZONS]


def original_horizons(first, second, bounds):
    comparison = compare_region(first, second, bounds)
    return [horizon_record(comparison, until) for until in HORIZONS]


def comparison_record(pair, pattern):
    coarse, fine = load_cases(pair, pattern)
    first, second = coarse["trajectory"], fine["trajectory"]
    regions = standard_regions(first[0])
    original = {name: original_horizons(first, second, bounds) for name, bounds in regions.items()}
    shared = {name: shared_horizons(shared_comparison(first, second, pair["shared_indices"], bounds))
              for name, bounds in (regions | localized_regions(first[0])).items()}
    return {"original_gate_comparison": original, "exact_shared_nodes": shared,
            "inputs": {key: case["metadata"] | {"name": case["name"]} for key, case in (("coarse", coarse), ("fine", fine))}}


def kernel_metadata(pair):
    keys = ("arrays_sha256", "source_sha256", "metadata_sha256", "derived_source_sha256", "settings", "gravity")
    return {name: {key: item["report"][key] for key in keys} | {"name": item["name"]}
            for name, item in (("coarse", pair["coarse"]), ("fine", pair["fine"]))}


def temporal_record(metadata):
    errors = metadata["time_step_refinement"]
    values = [errors[region]["max_"+key+"_difference"] for region in ("whole_domain", "selected_region")
              for key in ("U", "V", "S")]
    if not np.all(np.isfinite(values)) or min(values) < 0:
        raise ValueError("Time-step refinement must contain finite nonnegative component errors")
    return {"primary_step_myr": metadata["step_myr"], "refined_step_myr": metadata["step_myr"]/2,
            "errors": errors, "acceptance_assessed": False,
            "criterion": "run.py stores absolute max complex differences between dt and dt/2 at matching saved times, separately for whole/selected regions. U,V are km/s; S is dimensionless. It supplies no time-refinement pass flag or acceptance threshold; none is invented here."}


def temporal_records(cases):
    return {name: {grid: temporal_record(metadata) for grid, metadata in case["inputs"].items()}
            for name, case in cases.items()}


def make_report(pair, cases):
    spatial = {name: case["original_gate_comparison"] for name, case in cases.items()}
    return {"status": "completed_matched_kernel_fluid_refinement", "primary_scheme": SCHEME,
            "node_pair": [len(pair[key]["arrays"]["radius"]) for key in ("coarse", "fine")],
            "kernels": kernel_metadata(pair), "nested_restriction": pair["identity"],
            "new_fluid_spatial_comparison": spatial,
            "exact_shared_node_comparison": {name: case["exact_shared_nodes"] for name, case in cases.items()},
            "inputs": {name: case["inputs"] for name, case in cases.items()},
            "time_step_refinement": temporal_records(cases),
            "all_whole_domain_targets_pass": all(row["passes_weak_control_target"] for case in spatial.values() for row in case["whole_domain"]),
            "physical_hypothesis_validated": False,
            "gate": "Original unchanged criteria: max complex velocity difference <=0.02 km/s and density difference <=2% of the fine-grid peak through each of 20,50,100,200,300 Myr.",
            "comparison_scope": "Primary comparison retains the existing coarse-to-fine cubic interpolation. Exact shared-node comparisons use no interpolation or phase/amplitude alignment; they also report the maximum's radius and time. Their peak normalization uses the shared fine nodes only.",
            "localization_scope": "Fixed 0.5 kpc edge strips and their complementary interior are diagnostics, not relaxed acceptance regions. The selected 2..4.5 kpc region and whole-domain gate retain their original meanings.",
            "limits": "Same natural-cubic density basis, source samples, gravity quadrature, physical parameters, ramp and pressure boundaries. Nested gravity restriction is algebraically exact but does not prove gravity operator convergence or fluid evolution convergence. A failed fluid comparison is not a physical-theory exclusion."}


def run(coarse_name, fine_name, label="refined"):
    if not label or not all(character.isalnum() or character == "_" for character in label):
        raise ValueError("The output label must contain only letters, numbers and underscores")
    pair = load_pair(coarse_name, fine_name)
    report = make_report(pair, {name: comparison_record(pair, name) for name in PATTERNS})
    report["summary_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = OUTPUT/(label+"_summary.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": str(path), "nodes": report["node_pair"],
                      "all_whole_domain_targets_pass": report["all_whole_domain_targets_pass"]}), flush=True)
    return report


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Usage: python -m ngc2403_evolution_check.refinement_summary COARSE_KERNEL FINE_KERNEL [LABEL]")
    run(*sys.argv[1:])
