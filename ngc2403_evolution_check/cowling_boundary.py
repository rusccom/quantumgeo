"""Matched-step inward-boundary sensitivity of the Cowling fluid experiment."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_array

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record
from ngc2403_evolution_check.cowling_refinement import code_hashes as parent_code_hashes, file_digest
from ngc2403_evolution_check.diagnostics import amplitude_history
from ngc2403_evolution_check.dynamics import (
    SCHEME, assembled_operator_digest, evolve, evolution_operator, operator_digest, unpack_state, validate_operator)
from ngc2403_evolution_check.kernel import saved_arrays
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.spatial_error_localization import analyze_region, reconstructions

NAME = "cowling_boundary"
PARENT = "cowling_refinement"
INNER = .2529296875
PAIRS = ((1025, 1047, 22), (2049, 2093, 44))
HORIZONS = (20., 50., 100., 200., 300.)
REGIONS = {"whole_extended_domain": (INNER, 12.), "selected_region": (2., 4.5)}
SCOPE = ("Cowling boundary sensitivity only: J[S]=0, with the same saved continuous background and stellar "
         "potential. Move Rin from .5 to .2529296875kpc, keep S=0 and matching radial steps; no new gravity "
         "calculation. Fixed-region numerical convergence precedes interpretation of boundary differences. "
         "Neither a physical galactic boundary nor the full self-gravitating trajectory is validated.")


def read_json(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def save_json(name, report):
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def code_hashes():
    return parent_code_hashes() | {"ngc2403_evolution_check/cowling_boundary.py": file_digest(Path(__file__))}


def load_arrays(name, digest):
    path = OUTPUT/(name+".npz")
    if file_digest(path) != digest:
        raise ValueError("Saved arrays do not match their recorded digest: "+name)
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def load_inputs():
    parent = read_json(PARENT)
    if parent["status"] != "completed_Cowling_numerical_control" or parent["finest_nodes"] != 2049:
        raise ValueError("The completed2049-node Cowling experiment is required")
    if parent["code_sha256_start"] != parent["code_sha256_current"] or parent["code_sha256_current"] != parent_code_hashes():
        raise ValueError("Cowling source or implementation changed")
    shared = parent["shared_background"]
    arrays = load_arrays(Path(shared["arrays_file"]).stem, shared["arrays_sha256"])
    context = {"source": {"radius_kpc": arrays["source_radius_kpc"],
                          "gas_hi_surface0_msun_pc2": arrays["source_gas_hi_surface0_msun_pc2"]},
               "field": {"radius_kpc": arrays["gravity_radius_kpc"], "g0_kms2_kpc": arrays["force0"]},
               "star": {"phi2_kms2": arrays["star_phi"]}}
    return {"parent": parent, "shared": context, "parent_json_sha256": file_digest(OUTPUT/(PARENT+".json"))}


def initial_report(inputs):
    parent = inputs["parent"]
    return {"status": "in_progress", "model": "Cowling_boundary_sensitivity", "scope": SCOPE,
            "source_experiment": {"file": PARENT+".json", "sha256": inputs["parent_json_sha256"]},
            "shared_background": parent["shared_background"], "gravity_recomputed": False,
            "settings": parent["settings"] | {"inner_kpc": INNER}, "fluid_scheme": SCHEME,
            "grid_pairs": [list(pair) for pair in PAIRS], "horizons_myr": list(HORIZONS),
            "time_step_myr": .25, "finest_time_control_myr": .125,
            "code_sha256_start": code_hashes(), "kernels": {}, "cases": {}, "old_inputs": {},
            "common_grid_checks": {}, "spatial_comparisons": {}, "temporal_comparisons": {}, "boundary_sensitivity": {},
            "reproduction": "python -m ngc2403_evolution_check.cowling_boundary"}


def create_kernel(inputs, pair, report):
    old, count, offset = pair
    settings = report["settings"] | {"nodes": count}
    radius = np.linspace(INNER, settings["outer_kpc"], count)
    kernel = saved_arrays(inputs["shared"] | {"radius": radius}, np.zeros((count, count-2)))
    record = inputs["parent"]["kernels"][str(old)]
    old_kernel = load_arrays(Path(record["arrays_file"]).stem, record["arrays_sha256"])
    if not np.array_equal(radius[offset:], old_kernel["radius"]):
        raise ValueError("The old radii must coincide exactly after the declared offset")
    if np.any(old_kernel["kernel"]) or np.any(kernel["kernel"]):
        raise ValueError("Both boundary experiments must have exactly zero gas response J")
    name = NAME+"_kernel_n"+str(count)
    np.savez_compressed(OUTPUT/(name+".npz"), **kernel)
    report["kernels"][str(count)] = {"settings": settings, "model": "Cowling_J_equal_zero", "scope": SCOPE,
        "shared_background": report["shared_background"], "arrays_file": name+".npz",
        "arrays_sha256": file_digest(OUTPUT/(name+".npz")), "kernel_is_exactly_zero": True}
    save_json(name, report["kernels"][str(count)])
    return {"kernel": kernel, "old_kernel": old_kernel, "offset": offset, "old_nodes": old, "settings": settings}


def sparse_operator(kernel, settings, pattern):
    work = evolution_operator(kernel, settings, PATTERNS[pattern])
    digest = {"fluid_operator_sha256": operator_digest(work), "assembled_fluid_operator_sha256": assembled_operator_digest(work)}
    sparse = csr_array(work["matrix"])
    vector = np.exp(.173j*np.arange(len(work["forcing"])))
    dense, compressed = work["matrix"]@vector, sparse@vector
    error = float(np.max(abs(dense-compressed))/max(np.max(abs(dense)), 1e-30))
    if error > 1e-13 or not np.array_equal(work["matrix"], sparse.toarray()):
        raise ValueError("CSR conversion changed the Cowling operator")
    digest["csr_conversion"] = {"matrix_entries_identical": True, "complex_matvec_relative_difference": error,
                                 "nonzeros": int(sparse.nnz), "coefficient_truncation": False}
    work["matrix"] = sparse
    return work, digest


def load_old(inputs, pattern, context, work):
    name = PARENT+"_n"+str(context["old_nodes"])+"_"+pattern
    record = read_json(name)
    if record != inputs["parent"]["cases"][name]:
        raise ValueError("Old case JSON differs from its parent report")
    validate_operator(record, work)
    arrays = load_arrays(name, record["arrays_sha256"])
    return {"name": name, "radius": arrays["radius"], "time": arrays["time_myr"],
            "fields": unpack_state(arrays["states"], len(arrays["radius"])), "identity": record}


def physical_checks(context, works):
    new, old = works
    offset, radius = context["offset"], context["old_kernel"]["radius"]
    keys = ("star_phi", "force0", "force0_prime", "log_surface", "log_surface_prime", "log_surface_second")
    samples = {key: float(np.max(abs(context["kernel"][key][offset:]-context["old_kernel"][key]))) for key in keys}
    fields = [unpack_state(work["forcing"], len(work["radius"])) for work in works]
    mask = (radius >= 2.) & (radius <= 4.5)
    global_force = {key: float(np.max(abs(fields[0][key][offset:]-value))) for key, value in fields[1].items()}
    local_force = {key: float(np.max(abs(fields[0][key][offset:][mask]-value[mask]))) for key, value in fields[1].items()}
    if any(samples.values()) or any(local_force.values()):
        raise ValueError("Common physical samples or selected-region forcing changed")
    return {"physical_samples_max_difference_global_common": samples, "discrete_forcing_max_difference_selected": local_force,
            "discrete_forcing_max_difference_global_common": global_force, "units": "Forcing U,V:km/s/Myr; S:1/Myr, before stellar_strength and ramp. Omega²,kappa²:(km/s/kpc)².",
            "minimum_omega_squared": float(np.min(new["background"]["omega"]**2)),
            "minimum_kappa_squared": float(np.min(new["background"]["kappa2"])),
            "scope": "Physical samples agree exactly globally. Global discrete forcing may differ where the old boundary closure becomes an interior stencil."}


def run_step(work, digest, pattern, step, report):
    started, count = perf_counter(), len(work["radius"])
    name = NAME+"_n"+str(count)+"_"+pattern+("_halfstep" if step == .125 else "")
    times, states = evolve(work, step)
    history = amplitude_history(states, work)
    np.savez_compressed(OUTPUT/(name+".npz"), radius=work["radius"], time_myr=times, states=states, **history)
    record = digest | {"settings": work["settings"], "pattern_kms_kpc": work["pattern"], "step_myr": step,
        "model": "Cowling_boundary_sensitivity", "scope": SCOPE, "fluid_scheme": SCHEME,
        "kernel": report["kernels"][str(count)], "arrays_sha256": file_digest(OUTPUT/(name+".npz")),
        "peak_amplitudes": {key: float(np.max(value)) for key, value in history.items()},
        "runtime_seconds": perf_counter()-started, "code_sha256_start": report["code_sha256_start"]}
    save_json(name, record)
    report["cases"][name] = record
    print(name, "seconds", record["runtime_seconds"], flush=True)
    return {"name": name, "radius": work["radius"], "time": times, "fields": unpack_state(states, count)}


def numerical_comparison(pair, temporal=False):
    original = [tuple(case[key] for key in ("radius", "time", "fields")) for case in pair]
    if temporal:
        return {str(int(t)): {region: horizon_record(compare_region(*original, bounds), t)
                             for region, bounds in REGIONS.items()} for t in HORIZONS}
    if not np.array_equal(pair[0]["radius"], pair[1]["radius"][::2]):
        raise ValueError("The inward grids must be exactly nested")
    reconstructed = reconstructions(pair)
    return {str(int(t)): {region: analyze_region(pair, reconstructed, bounds, t)
                         for region, bounds in REGIONS.items()} for t in HORIZONS}


def boundary_comparison(pair, offset):
    old, new = pair
    if not np.array_equal(old["radius"], new["radius"][offset:]) or not np.array_equal(old["time"], new["time"]):
        raise ValueError("Boundary sensitivity requires exact common radii and times")
    mask = (old["radius"] >= 2.) & (old["radius"] <= 4.5)
    difference = {key: np.max(abs(value[:, mask]-new["fields"][key][:, offset:][:, mask]), axis=1)
                  for key, value in old["fields"].items()}
    peak = {key: np.max(abs(value[:, offset:][:, mask]), axis=1) for key, value in new["fields"].items()}
    return {"time": old["time"], "difference": difference, "peak": peak}


def sensitivity_records(comparison, numerics, parent):
    output = {}
    for t in HORIZONS:
        key = str(int(t))
        row = horizon_record(comparison, t)
        row.pop("passes_weak_control_target")
        row.pop("target")
        checks = {"new_spatial": numerics[0][key]["selected_region"]["original_gate_unchanged"]["passes_weak_control_target"],
                  "new_temporal": numerics[1][key]["selected_region"]["passes_weak_control_target"],
                  "old_spatial": parent["spatial"]["1025_to_2049"][key]["selected_region"]["original_gate_unchanged"]["passes_weak_control_target"],
                  "old_temporal": parent["temporal"]["selected_region"][key]["passes_weak_control_target"]}
        output[key] = row | {"local_numerical_controls": checks, "local_controls_pass": all(checks.values()),
                            "interpretation": "Domain-condition sensitivity, not an observational residual or a numerical-error gate."}
    return output


def run_resolution(inputs, context, pattern, report):
    work, digest = sparse_operator(context["kernel"], context["settings"], pattern)
    old_settings = inputs["parent"]["settings"] | {"nodes": context["old_nodes"]}
    old_work = evolution_operator(context["old_kernel"], old_settings, PATTERNS[pattern])
    old = load_old(inputs, pattern, context, old_work)
    key = pattern+"_n"+str(context["settings"]["nodes"])
    report["common_grid_checks"][key] = physical_checks(context, (work, old_work))
    report["old_inputs"][old["name"]] = old["identity"]
    del old_work
    current = run_step(work, digest, pattern, .25, report)
    return current, old, work, digest


def run_pattern(inputs, contexts, pattern, report):
    current, old = {}, {}
    for count, context in contexts.items():
        current[count], old[count], work, digest = run_resolution(inputs, context, pattern, report)
    fine = max(contexts)
    half = run_step(work, digest, pattern, .125, report)
    spatial = numerical_comparison((current[min(contexts)], current[fine]))
    temporal = numerical_comparison((current[fine], half), True)
    report["spatial_comparisons"][pattern], report["temporal_comparisons"][pattern] = spatial, temporal
    boundary = boundary_comparison((old[fine], current[fine]), contexts[fine]["offset"])
    parent = {kind: inputs["parent"][kind+"_comparisons"][pattern] for kind in ("spatial", "temporal")}
    report["boundary_sensitivity"][pattern] = sensitivity_records(boundary, (spatial, temporal), parent)
    save_json(NAME, report)


def run():
    inputs = load_inputs()
    report = initial_report(inputs)
    save_json(NAME, report)
    contexts = {pair[1]: create_kernel(inputs, pair, report) for pair in PAIRS}
    for pattern in PATTERNS:
        run_pattern(inputs, contexts, pattern, report)
    report["code_sha256_current"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_current"]
    report["status"] = "completed_Cowling_boundary_control"
    save_json(NAME, report)
    print("completed", report["implementation_unchanged_during_run"], flush=True)
    return report


if __name__ == "__main__":
    run()
