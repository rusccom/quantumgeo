"""Compare the corrected gravity discretization with retained diagnostic runs."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.provenance import source_digest
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source

HORIZONS = (20., 50., 100., 200., 300.)
REGIONS = {"whole_domain": [.5, 12.], "selected_region": [2., 4.5]}
BASELINE_SCHEME = "SBP(2,1)"
PHYSICAL_SETTINGS = ("inner_kpc", "outer_kpc", "sound_kms", "mode", "stellar_strength", "ramp_myr", "duration_myr")


def read_json(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def load_arrays(name):
    with np.load(OUTPUT/(name+".npz")) as archive:
        return {key: archive[key] for key in archive.files}


def arrays_digest(name):
    return hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest()


def validate_radius(arrays, settings):
    radius = arrays["radius"]
    expected = np.linspace(settings["inner_kpc"], settings["outer_kpc"], settings["nodes"])
    if radius.shape != expected.shape or not np.allclose(radius, expected, rtol=0., atol=1e-12):
        raise ValueError("Saved radial nodes disagree with the JSON settings")
    if any(not np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError("Saved arrays must all be finite")


def validate_source_identity(report, strict):
    source = load_source()
    if any(report[key] != source[key] for key in ("source_sha256", "metadata_sha256")):
        raise ValueError("Kernel JSON disagrees with the observed source or metadata")
    if strict:
        sampled, _ = resampled_source(source, report["settings"]["source_spacing_kpc"])
        if report["derived_source_sha256"] != source_digest(sampled):
            raise ValueError("Kernel JSON disagrees with the actual derived source arrays")


def validate_kernel_record(name, arrays, report, strict):
    validate_radius(arrays, report["settings"])
    count = report["settings"]["nodes"]
    if arrays["kernel"].shape != (count, count-2):
        raise ValueError("Kernel shape disagrees with the JSON node count")
    if any(arrays[key].shape != (count,) for key in ("star_phi", "force0", "log_surface")):
        raise ValueError("Kernel background arrays must share the radial grid")
    validate_source_identity(report, strict)
    if strict and report["arrays_sha256"] != arrays_digest(name):
        raise ValueError("Kernel NPZ does not match its JSON digest")


def validate_evolution_arrays(arrays, settings):
    validate_radius(arrays, settings)
    times = arrays["time_myr"]
    if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Evolution times must be a strictly increasing vector")
    if not np.allclose(times[[0, -1]], [0., settings["duration_myr"]], rtol=0., atol=1e-10):
        raise ValueError("Evolution times disagree with the stated duration")
    if arrays["states"].shape != (len(times), 3*settings["nodes"]-2):
        raise ValueError("Evolution state shape disagrees with the JSON settings")


def validate_run_kernel_settings(report, kernel):
    geometry = ("inner_kpc", "outer_kpc", "nodes", "mode")
    if any(report["settings"][key] != kernel["settings"][key] for key in geometry):
        raise ValueError("Evolution and kernel geometry or harmonic mode differ")
    if report["source_sha256"] != kernel["source_sha256"]:
        raise ValueError("Evolution and kernel observed source hashes differ")


def validate_evolution_record(name, arrays, report, expected_scheme):
    validate_evolution_arrays(arrays, report["settings"])
    if report["fluid_scheme"] != expected_scheme:
        raise ValueError("Evolution fluid scheme differs from the requested comparison")
    kernel = read_json(report["kernel"])
    validate_kernel_record(report["kernel"], load_arrays(report["kernel"]), kernel, True)
    if report["projection"] != kernel["projection"]:
        raise ValueError("Evolution and kernel gravity projections differ")
    validate_run_kernel_settings(report, kernel)
    if report["settings"]["source_spacing_kpc"] != kernel["settings"]["source_spacing_kpc"]:
        raise ValueError("Evolution and kernel source sampling differ")
    if any(report[key] != kernel[key] for key in ("metadata_sha256", "derived_source_sha256")):
        raise ValueError("Evolution and kernel source identities differ")
    if report["arrays_sha256"] != arrays_digest(name):
        raise ValueError("Evolution NPZ does not match its JSON digest")
    if report["kernel_npz_sha256"] != kernel["arrays_sha256"]:
        raise ValueError("Evolution refers to a different kernel NPZ")


def validate_historical_record(arrays, report):
    validate_evolution_arrays(arrays, report["settings"])
    kernel = read_json(report["kernel"])
    validate_kernel_record(report["kernel"], load_arrays(report["kernel"]), kernel, False)
    validate_run_kernel_settings(report, kernel)


def evolution(nodes, pattern, corrected):
    tag = "_quadrature" if corrected else ""
    name = f"evolution_n{nodes}_outer12p0{tag}_{pattern}"
    arrays, report = load_arrays(name), read_json(name)
    if report["settings"]["nodes"] != nodes or report["pattern_kms_kpc"] != PATTERNS[pattern]:
        raise ValueError("Evolution filename disagrees with the node count or pattern speed")
    if corrected:
        validate_evolution_record(name, arrays, report, BASELINE_SCHEME)
    else:
        validate_historical_record(arrays, report)
    radius = arrays["radius"]
    return radius, arrays["time_myr"], unpack_state(arrays["states"], len(radius))


def regions(first, second):
    return {name: [horizon_record(compare_region(first, second, bounds), time) for time in HORIZONS]
            for name, bounds in REGIONS.items()}


def validate_comparison_inputs(first_name, second_name, same_sampling):
    first, second = read_json(first_name), read_json(second_name)
    if any(first["settings"][key] != second["settings"][key] for key in PHYSICAL_SETTINGS):
        raise ValueError("Compared trajectories have different physical or ramp settings")
    if first["pattern_kms_kpc"] != second["pattern_kms_kpc"]:
        raise ValueError("Compared trajectories have different pattern speeds")
    if same_sampling and first["derived_source_sha256"] != second["derived_source_sha256"]:
        raise ValueError("Fluid refinement must retain the same sampled source")
    if same_sampling and read_json(first["kernel"])["gravity"] != read_json(second["kernel"])["gravity"]:
        raise ValueError("Fluid refinement must retain the same gravity quadrature")


def spatial_comparison(pattern):
    names = [f"evolution_n{nodes}_outer12p0_quadrature_{pattern}" for nodes in (129, 257)]
    validate_comparison_inputs(*names, True)
    return regions(evolution(129, pattern, True), evolution(257, pattern, True))


def historical_change(nodes, pattern):
    names = [f"evolution_n{nodes}_outer12p0{tag}_{pattern}" for tag in ("", "_quadrature")]
    validate_comparison_inputs(*names, False)
    return regions(evolution(nodes, pattern, False), evolution(nodes, pattern, True))


def weighted_asymmetry(kernel):
    radius = kernel["radius"][1:-1]
    weight = radius*np.exp(kernel["log_surface"][1:-1])*(radius[1]-radius[0])
    matrix = np.sqrt(weight)[:, None]*kernel["kernel"][1:-1]/np.sqrt(weight)[None, :]
    return float(np.linalg.norm(matrix-matrix.T)/np.linalg.norm(matrix))


def kernel_comparison(nodes):
    prefix = f"kernel_n{nodes}_outer12p0"
    old, new = load_arrays(prefix), load_arrays(prefix+"_quadrature")
    validate_kernel_record(prefix, old, read_json(prefix), False)
    validate_kernel_record(prefix+"_quadrature", new, read_json(prefix+"_quadrature"), True)
    difference = new["kernel"]-old["kernel"]
    return {"nodes": nodes, "old_to_new_relative_frobenius": float(np.linalg.norm(difference)/np.linalg.norm(new["kernel"])),
            "maximum_entry_difference_kms2": float(np.max(abs(difference))),
            "old_weighted_asymmetry": weighted_asymmetry(old), "new_weighted_asymmetry": weighted_asymmetry(new),
            "old_positive_entries": int(np.count_nonzero(old["kernel"] > 0)),
            "new_positive_entries": int(np.count_nonzero(new["kernel"] > 0)),
            "historical_identity_scope": "Old kernel has no NPZ/derived-source digest or complete effective-options record. Its matching source-metadata hash links the declared primary ell/a0; this is distinct from directly recording all runtime options.",
            "scope": "Collocated midplane-receiver kernel with finite-height sources. Weighted asymmetry is a diagnostic, not an action-energy theorem or a correction by symmetrization."}


def diagnostic_references():
    names = ("local_quadrature", "kernel_resolution_controls", "kernel_source_grid_controls",
             "kernel_source_grid_refinement", "kernel_source_grid_fine_refinement", "kernel_fine_source_gravity",
             "boundary_continuity_diagnostic", "boundary_quadrature_diagnostic")
    paths = [OUTPUT/(name+".json") for name in names]
    paths += [Path("ngc2403_gravity_response/results")/(name+".json") for name in
              ("radial_grid_validation", "mesh_tail_primary5pc", "thread_columns_benchmark")]
    return {path.stem: {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths if path.exists()}


def annotate_runs(spatial):
    for nodes in (129, 257):
        for pattern, comparison in spatial.items():
            name = f"evolution_n{nodes}_outer12p0_quadrature_{pattern}"
            report = read_json(name)
            report["spatial_refinement_artifact"] = "quadrature_summary.json"
            report["whole_annulus_spatial_targets_pass"] = all(row["passes_weak_control_target"] for row in comparison["whole_domain"])
            report["spatial_refinement_scope"] = "Selected-direction gravity controls and fluid-grid comparison are separate. This is a conditional linear experiment, not a validated nonlinear galaxy prediction."
            (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main():
    spatial = {name: spatial_comparison(name) for name in PATTERNS}
    changes = {str(nodes): {name: historical_change(nodes, name) for name in PATTERNS} for nodes in (129, 257)}
    report = {"status": "completed_local_gravity_correction_and_time_comparison", "physical_hypothesis_validated": False,
              "kernels": {str(nodes): kernel_comparison(nodes) for nodes in (129, 257)},
              "new_fluid_spatial_comparison": spatial, "old_to_corrected_trajectory_change": changes,
              "input_validation": {"new_baseline": "Strict SBP(2,1), settings, sampled-source identity and NPZ/JSON digest checks.",
                                   "historical_comparisons": "Historical diagnostics only. Old JSON lacks a fluid_scheme, NPZ/derived-source digests and complete effective-options record. Matching source metadata identifies the declared primary ell/a0; no old-scheme validation or cryptographic array binding is claimed."},
              "diagnostic_references": diagnostic_references(),
              "all_direction_gravity_operator_convergence_established": False,
              "gravity_parameters": read_json("kernel_n257_outer12p0_quadrature")["gravity"],
              "scope": "The new baseline uses the explicit gravity parameters recorded here, preserved continuous baryonic profiles, vertical heights, pressure boundary and SBP(2,1) fluid discretization. Gravity quadrature and source sampling are refined. The old-run comparison is historical, with incomplete provenance. No physical fit, damping, phase alignment or kernel symmetrization.",
              "next": "Resolve fluid boundary and radial derivative errors; independently validate source representation and source/receiver vertical projection before a nonlinear observed-galaxy prediction."}
    (OUTPUT/"quadrature_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    annotate_runs(spatial)
    print({name: rows["whole_domain"][-1] for name, rows in spatial.items()}, flush=True)


if __name__ == "__main__":
    main()
