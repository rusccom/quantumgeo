"""Separate gas-height model changes from matched-grid numerical convergence."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import horizon_record
from ngc2403_evolution_check.dynamics import equilibrium
from ngc2403_evolution_check.height_archive import (
    archived_case, archived_kernel, file_digest, match_kernel_inputs, match_trajectories, trajectory_metadata)
from ngc2403_evolution_check.quadrature_summary import HORIZONS, REGIONS, read_json, weighted_asymmetry
from ngc2403_evolution_check.radial_derivative import derivative_matrix
from ngc2403_evolution_check.refinement_summary import load_case, shared_comparison
from ngc2403_evolution_check.run import PATTERNS, load_kernel
from ngc2403_gravity_response import load_source

NODES = (129, 257, 513)
PAIR_REPORTS = ("height129_257_summary", "height257_513_summary")
CONTROLS = ("height_receiver_controls", "height_gravity_controls", "height_background_controls", "height_narrow_controls")
CASE_KEYS = ("arrays_sha256", "kernel_npz_sha256", "fluid_scheme", "fluid_operator_sha256",
             "settings", "pattern_kms_kpc", "step_myr", "time_step_refinement", "name")


def pending_inputs(control_names=CONTROLS):
    kernels = ["kernel_n"+str(count)+"_outer12p0"+tag for count in NODES for tag in ("_height", "_refined")]
    cases = [name.replace("kernel", "evolution")+"_"+pattern+"_sbp42" for name in kernels for pattern in PATTERNS]
    paths = [OUTPUT/(name+extension) for name in kernels+cases for extension in (".json", ".npz")]
    paths += [OUTPUT/(name+".json") for name in (*PAIR_REPORTS, *control_names)]
    return [path.name for path in paths if not path.is_file()]


def height_kernel(nodes):
    name = "kernel_n"+str(nodes)+"_outer12p0_height"
    arrays, report = load_kernel(name)
    return {"name": name, "arrays": arrays, "report": report}


def kernel_identity(kernel):
    keys = ("arrays_sha256", "source_sha256", "metadata_sha256", "derived_source_sha256", "settings", "gravity")
    return {key: kernel["report"][key] for key in keys} | {
        "name": kernel["name"], "metadata_file_sha256": file_digest(kernel["name"])}


def derived_profiles(kernel):
    arrays, settings = kernel["arrays"], kernel["report"]["settings"]
    radius = arrays["radius"]
    background = equilibrium(arrays, settings)
    derivative = derivative_matrix(radius)
    radial, tangent = -derivative@arrays["star_phi"], -1j*settings["mode"]*arrays["star_phi"]/radius
    if np.any(arrays["force0"] <= 0):
        raise ValueError("Circular-speed comparison requires positive monopole radial force")
    return {"force0": arrays["force0"], "force0_prime": arrays["force0_prime"], "star_phi": arrays["star_phi"],
            "gas_rotation_kms": radius*background["omega"], "circular_speed_kms": np.sqrt(radius*arrays["force0"]),
            "omega_kms_kpc": background["omega"], "kappa2": background["kappa2"],
            "stellar_radial_force": radial, "stellar_azimuthal_force": tangent,
            "stellar_force_norm": np.hypot(abs(radial), abs(tangent))}


def field_change(old, new, radius):
    delta = abs(new-old)
    index = int(np.argmax(delta))
    old_peak, new_peak = float(np.max(abs(old))), float(np.max(abs(new)))
    maximum = float(delta[index])
    return {"maximum_absolute_change": maximum, "radius_of_maximum_kpc": float(radius[index]),
            "relative_over_archived_peak": maximum/max(old_peak, 1e-30),
            "relative_over_height_peak": maximum/max(new_peak, 1e-30),
            "archived_peak_magnitude": old_peak, "height_peak_magnitude": new_peak}


def profile_change(old, new, radius):
    result = {}
    for name, bounds in REGIONS.items():
        mask = (radius >= bounds[0]) & (radius <= bounds[1])
        result[name] = {key: field_change(old[key][mask], new[key][mask], radius[mask]) for key in old}
    return result


def kernel_change(old, new):
    a, b = old["arrays"]["kernel"], new["arrays"]["kernel"]
    difference = b-a
    return {"relative_frobenius_over_archived": float(np.linalg.norm(difference)/np.linalg.norm(a)),
            "relative_frobenius_over_height": float(np.linalg.norm(difference)/np.linalg.norm(b)),
            "maximum_entry_change_kms2": float(np.max(abs(difference))),
            "archived_diagonal_weighted_asymmetry": weighted_asymmetry(old["arrays"]),
            "height_diagonal_weighted_asymmetry": weighted_asymmetry(new["arrays"]),
            "scope": "Same natural-cubic fractional-density basis on identical nodes. These matrix and diagonal R Sigma0 dR metrics describe the model change; they establish neither operator-norm convergence nor an exact discrete gravity-energy identity."}


def profile_records(old, new, arrays):
    before, after = derived_profiles(old), derived_profiles(new)
    count, radius = len(old["arrays"]["radius"]), old["arrays"]["radius"]
    arrays["n"+str(count)+"__radius_kpc"] = radius
    arrays.update({"n"+str(count)+"__"+stage+"__"+key: value
                   for stage, values in (("midplane", before), ("height", after)) for key, value in values.items()})
    return profile_change(before, after, radius)


def change_horizon(comparison, until):
    measured = horizon_record(comparison, until)
    return {"through_myr": measured["through_myr"], "maximum_absolute_change": measured["maximum_difference"],
            "relative_change_over_height_peak": measured["relative_difference_over_fine_peak"],
            "interpretation": "Projection/model change at fixed fluid nodes; this is not a spatial-error gate or observational residual."}


def save_time_profiles(comparison, old, key, arrays):
    arrays[key+"__time_myr"] = comparison["time"]
    for component in ("U", "V", "S"):
        arrays[key+"__height_peak_"+component] = comparison["peak"][component]
        arrays[key+"__maximum_change_"+component] = comparison["difference"][component]
        arrays[key+"__midplane_peak_"+component] = old["peak"][component]


def case_changes(old_kernel, new_kernel, pattern, arrays):
    old, new = archived_case(old_kernel, pattern), load_case(new_kernel, pattern)
    new["metadata"] = trajectory_metadata(new["name"], read_json(new["name"]))
    match_trajectories(old, new)
    regions = {}
    indices = np.arange(len(old["trajectory"][0]))
    for name, bounds in REGIONS.items():
        compared = shared_comparison(old["trajectory"], new["trajectory"], indices, bounds)
        before = shared_comparison(old["trajectory"], old["trajectory"], indices, bounds)
        key = "n"+str(len(old["trajectory"][0]))+"__"+pattern+"__"+name
        save_time_profiles(compared, before, key, arrays)
        regions[name] = [change_horizon(compared, until) for until in HORIZONS]
    return {"regions": regions, "inputs": {"archived_midplane": old["metadata"], "height": new["metadata"]},
            "matching_saved_nodes_and_times": True, "spatial_interpolation": False, "amplitude_or_phase_alignment": False}


def node_record(nodes, arrays):
    old, new = archived_kernel(nodes), height_kernel(nodes)
    matching = match_kernel_inputs(old, new)
    attribution = "coherent_projection_change" if matching["exact_same_gravity_options"] else "projection_plus_gravity_resolution_change"
    return {"inputs": {"archived_midplane": kernel_identity(old), "height": kernel_identity(new)},
            "matching_inputs": matching, "attribution": attribution, "height_projection": new["report"]["projection"],
            "profiles": profile_records(old, new, arrays), "gas_kernel": kernel_change(old, new),
            "time_evolution": {pattern: case_changes(old, new, pattern, arrays) for pattern in PATTERNS}}


def check_pair_inputs(report, node, label):
    identity = node["inputs"]["height"].copy()
    identity.pop("metadata_file_sha256")
    if report["kernels"][label] != identity:
        raise ValueError("Spatial convergence report uses another height kernel")
    for pattern in PATTERNS:
        metadata = node["time_evolution"][pattern]["inputs"]["height"]
        expected = {key: metadata[key] for key in CASE_KEYS}
        if report["inputs"][pattern][label] != expected:
            raise ValueError("Spatial convergence report uses another height trajectory or settings")


def refinement_reports(nodes):
    reports = []
    for name, pair in zip(PAIR_REPORTS, ((129, 257), (257, 513))):
        report = read_json(name)
        if report["node_pair"] != list(pair):
            raise ValueError("Unexpected grid pair in the saved height refinement report")
        for label, count in zip(("coarse", "fine"), pair):
            check_pair_inputs(report, nodes[str(count)], label)
        reports.append({"file": name+".json", "sha256": file_digest(name), "node_pair": report["node_pair"],
                        "all_whole_domain_targets_pass": report["all_whole_domain_targets_pass"],
                        "comparisons": report["new_fluid_spatial_comparison"]})
    return reports


def control_references(names):
    return {name: {"file": name+".json", "sha256": file_digest(name), "status": read_json(name)["status"]}
            for name in names}


def save_report(report, arrays):
    path = OUTPUT/"height_stage_profiles.npz"
    np.savez_compressed(path, **arrays)
    report["profiles"] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    report["analysis_code_sha256"] = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                      for name in ("height_stage_analysis.py", "height_archive.py", "height_stage_plot.py")}
    (OUTPUT/"height_stage_analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def run(control_names=CONTROLS):
    missing = pending_inputs(control_names)
    if missing:
        raise FileNotFoundError("Complete the declared stage artifacts first: "+", ".join(missing))
    arrays, source = {}, load_source()
    nodes = {str(count): node_record(count, arrays) for count in NODES}
    report = {"status": "completed_height_projection_stage_analysis", "nodes": nodes,
              "height_spatial_refinement": refinement_reports(nodes), "controls": control_references(control_names),
              "shared_heights_kpc": {key: source[key] for key in ("star_height_kpc", "gas_height_kpc")},
              "physical_hypothesis_validated": False, "archive_runtime_reactivated": False,
              "archive_scope": "Explicit hash-checked analysis of the completed '_refined' midplane artifacts. Current production kernel loading is not relaxed. Archived SBP equation/input digests are recomputed with D/H and raw kernel inputs; no archived gravity implementation or dynamics is executed.",
              "scope": "The height model rebuilds monopole, pressure-corrected rotation, stellar forcing and gas feedback together. Source arrays/heights, physical gravity, fluid boundaries, sound speed, ramp, pattern and amplitude stay fixed. Any numerical gravity-option change is separately flagged. Model differences have no spatial-error acceptance gate.",
              "profile_units": "force0 is positive dPhi0/dR in (km/s)^2/kpc; force0_prime in (km/s)^2/kpc^2. Rotation is km/s, omega km/s/kpc, kappa2 (km/s/kpc)^2. Stellar forces are -D phi_star and -im phi_star/R at unit stellar strength, before the common ramp and strength0.005.",
              "figure": "height_stage_diagnostics.png"}
    save_report(report, arrays)
    print(report["status"], {str(row["node_pair"]): row["all_whole_domain_targets_pass"] for row in report["height_spatial_refinement"]}, flush=True)
    return report


if __name__ == "__main__":
    run()
