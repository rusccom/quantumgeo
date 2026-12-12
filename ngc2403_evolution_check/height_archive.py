"""Explicit read-only analysis of the completed archived midplane experiment."""
import hashlib
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import kernel_input_digest, unpack_state, validate_operator
from ngc2403_evolution_check.provenance import source_digest
from ngc2403_evolution_check.quadrature_summary import (
    HORIZONS, load_arrays, read_json, validate_evolution_arrays, validate_radius)
from ngc2403_evolution_check.radial_derivative import derivative_matrix, norm_weights
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source


def file_digest(name, extension=".json"):
    return hashlib.sha256((OUTPUT/(name+extension)).read_bytes()).hexdigest()


def archived_bundle(name):
    report = read_json(name)
    if report["arrays_sha256"] != file_digest(name, ".npz"):
        raise ValueError("Archived NPZ disagrees with its saved metadata")
    arrays = load_arrays(name)
    if any(not np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError("Archived arrays must be finite")
    return arrays, report


def source_guard(report):
    source = load_source()
    if any(report[key] != source[key] for key in ("source_sha256", "metadata_sha256")):
        raise ValueError("Archived source/metadata no longer matches the shared observed input")
    sampled, _ = resampled_source(source, report["settings"]["source_spacing_kpc"])
    if source_digest(sampled) != report["derived_source_sha256"]:
        raise ValueError("Archived sampled density profiles or heights differ")


def archived_kernel(nodes):
    name = "kernel_n"+str(nodes)+"_outer12p0_refined"
    arrays, report = archived_bundle(name)
    if "projection" in report or "midplane" not in report["scope"]["gravity"]:
        raise ValueError("This reader only analyzes the explicitly archived midplane experiment")
    if report["settings"]["nodes"] != nodes or not report["validation"]["passes"]:
        raise ValueError("Archived kernel nodes or superposition check differ")
    validate_radius(arrays, report["settings"])
    if arrays["kernel"].shape != (nodes, nodes-2):
        raise ValueError("Archived kernel dimensions differ")
    if any(value.shape != (nodes,) for key, value in arrays.items() if key != "kernel"):
        raise ValueError("Archived background arrays must share the radial grid")
    source_guard(report)
    return {"name": name, "arrays": arrays, "report": report}


def canonical_work(kernel, report):
    radius = kernel["arrays"]["radius"]
    return {"radius": radius, "derivative": derivative_matrix(radius), "norm_weights": norm_weights(radius),
            "settings": report["settings"], "pattern": report["pattern_kms_kpc"],
            "kernel_input_sha256": kernel_input_digest(kernel["arrays"])}


def trajectory_metadata(name, report):
    keys = ("arrays_sha256", "kernel_npz_sha256", "fluid_scheme", "fluid_operator_sha256",
            "source_sha256", "metadata_sha256", "derived_source_sha256", "settings", "pattern_kms_kpc", "step_myr", "time_step_refinement")
    return {key: report[key] for key in keys} | {"name": name, "metadata_file_sha256": file_digest(name)}


def archived_case(kernel, pattern):
    name = kernel["name"].replace("kernel", "evolution")+"_"+pattern+"_sbp42"
    arrays, report = archived_bundle(name)
    if "projection" in report or report["kernel"] != kernel["name"]:
        raise ValueError("Archived trajectory must belong to this explicit midplane kernel")
    if report["pattern_kms_kpc"] != PATTERNS[pattern] or report["settings"] != kernel["report"]["settings"]:
        raise ValueError("Archived trajectory settings or pattern differ")
    if report["kernel_npz_sha256"] != kernel["report"]["arrays_sha256"]:
        raise ValueError("Archived trajectory links another kernel array")
    if any(report[key] != kernel["report"][key] for key in ("source_sha256", "metadata_sha256", "derived_source_sha256")):
        raise ValueError("Archived trajectory source identities differ")
    validate_evolution_arrays(arrays, report["settings"])
    validate_operator(report, canonical_work(kernel, report))
    if not all(np.any(arrays["time_myr"] == value) for value in HORIZONS):
        raise ValueError("Archived trajectory lacks a declared saved horizon")
    trajectory = arrays["radius"], arrays["time_myr"], unpack_state(arrays["states"], len(arrays["radius"]))
    return {"name": name, "trajectory": trajectory, "metadata": trajectory_metadata(name, report)}


def match_kernel_inputs(old, new):
    a, b = old["report"], new["report"]
    if any(a["settings"][key] != b["settings"][key] for key in a["settings"]):
        raise ValueError("Projection comparison changed an archived physical or source-grid setting")
    if set(b["settings"])-set(a["settings"]) != {"receiver_order", "background_spacing_kpc"}:
        raise ValueError("Unexpected new settings in the projection-only experiment")
    if any(a[key] != b[key] for key in ("source_sha256", "metadata_sha256", "derived_source_sha256")):
        raise ValueError("Projection comparison requires the exact same observed and sampled source")
    if any(a["gravity"][key] != b["gravity"][key] for key in ("a0_kms2_kpc", "ell_kpc")):
        raise ValueError("Projection comparison changed the physical gravity parameters")
    keys = ("radius", "log_surface", "log_surface_prime", "log_surface_second")
    if any(not np.array_equal(old["arrays"][key], new["arrays"][key]) for key in keys):
        raise ValueError("Projection comparison changed radial nodes or gas density/pressure profiles")
    return {"exact_same_gravity_options": a["gravity"] == b["gravity"],
            "shared_physical_settings_and_sampled_source": True,
            "archived_gravity_options": a["gravity"], "height_gravity_options": b["gravity"]}


def match_trajectories(old, new):
    a, b = old["metadata"], new["metadata"]
    if any(a["settings"][key] != b["settings"][key] for key in a["settings"]):
        raise ValueError("Trajectory comparison changed physical/ramp/source settings")
    if a["pattern_kms_kpc"] != b["pattern_kms_kpc"] or a["step_myr"] != b["step_myr"]:
        raise ValueError("Trajectory comparison changed pattern speed or time step")
    if any(not np.array_equal(old["trajectory"][index], new["trajectory"][index]) for index in (0, 1)):
        raise ValueError("Model-change comparison requires exactly identical saved radii and times")
