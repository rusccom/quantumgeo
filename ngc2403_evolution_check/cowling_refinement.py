"""Fluid refinement with perturbed gas gravity set to zero, not a galaxy model."""
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_array

from ngc2403_evolution_check.config import BASE, GRAVITY, OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record
from ngc2403_evolution_check.diagnostics import amplitude_history
from ngc2403_evolution_check.dynamics import (
    SCHEME, assembled_operator_digest, evolve, evolution_operator, operator_digest, unpack_state)
from ngc2403_evolution_check.kernel import preparation, saved_arrays
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.spatial_error_localization import analyze_region, reconstructions

NAME = "cowling_refinement"
NODES = (129, 257, 513, 1025, 2049)
HORIZONS = (20., 50., 100., 200., 300.)
REGIONS = {"whole_domain": (.5, 12.), "selected_region": (2., 4.5), "inner_region": (.5, 1.5)}
SETTINGS = BASE | {"source_spacing_kpc": .0015625, "nodes": 129}
OPTIONS = GRAVITY | {"radial_count": 1801, "max_degree": 512, "angular_count": 768,
                    "ell_kpc": .0001, "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": .0025}}
SCOPE = ("Cowling numerical experiment: J[S] is identically zero; the axisymmetric stellar+gas background, "
         "stellar m2 forcing, sound speed, ramp, S=0 endpoints and SBP(4,2) equations are unchanged. "
         "No conclusion about full perturbed self-gravity, nonlinear galaxy validity or a physical boundary follows.")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes():
    names = ("cowling_refinement.py", "dynamics.py", "radial_derivative.py", "convergence.py",
             "spatial_error_localization.py", "diagnostics.py", "run.py")
    extra = {"ngc2403_evolution_check/"+name: file_digest(Path(__file__).parent/name) for name in names}
    return implementation_hashes() | extra


def save_json(name, report):
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def initial_report():
    return {"status": "in_progress", "model": "Cowling_J_equal_zero", "scope": SCOPE,
            "settings": SETTINGS, "gravity": OPTIONS, "fluid_scheme": SCHEME, "nodes": list(NODES),
            "horizons_myr": list(HORIZONS), "finest_nodes": NODES[-1],
            "extension_reason": "The previous513-to1025 static20Myr original density gate was2.0703%, above the unchanged2% threshold. Add2049 and all five primary horizons; no full-gravity claim.",
            "time_step_myr": .25, "finest_time_control_myr": .125,
            "code_sha256_start": code_hashes(), "kernels": {}, "cases": {},
            "spatial_comparisons": {}, "temporal_comparisons": {},
            "reproduction": "python -m ngc2403_evolution_check.cowling_refinement",
            "sparse_api": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html"}


def save_shared(work, report):
    source, field, star = work["source"], work["field"], work["star"]
    name = NAME+"_shared_background"
    arrays = {"gravity_radius_kpc": field["radius_kpc"], "force0": field["g0_kms2_kpc"],
              "star_phi": star["phi2_kms2"], "star_dphi": star["dphi2_kms2_kpc"]}
    arrays.update({"source_"+key: value for key, value in source.items() if isinstance(value, np.ndarray)})
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays)
    identity = {key: source[key] for key in ("source_sha256", "metadata_sha256", "source_sampling")}
    identity.update({"derived_source_sha256": source_digest(source), "arrays_file": name+".npz",
                     "arrays_sha256": file_digest(OUTPUT/(name+".npz")), "gravity": work["prepared"]["options"]})
    report["shared_background"] = identity
    return identity


def make_kernel(shared, count, report):
    settings = SETTINGS | {"nodes": count}
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], count)
    kernel = saved_arrays(shared | {"radius": radius}, np.zeros((count, count-2)))
    name = NAME+"_kernel_n"+str(count)
    np.savez_compressed(OUTPUT/(name+".npz"), **kernel)
    record = {"model": "Cowling_J_equal_zero", "settings": settings, "gravity": OPTIONS, "scope": SCOPE,
              "shared_background": report["shared_background"], "kernel_is_exactly_zero": bool(np.all(kernel["kernel"] == 0)),
              "arrays_file": name+".npz", "arrays_sha256": file_digest(OUTPUT/(name+".npz"))}
    save_json(name, record)
    report["kernels"][str(count)] = record
    return kernel


def nested_background_check(kernels):
    output = {}
    keys = ("star_phi", "force0", "force0_prime", "log_surface", "log_surface_prime", "log_surface_second")
    for coarse, fine in zip(NODES[:-1], NODES[1:]):
        if not np.array_equal(kernels[coarse]["radius"], kernels[fine]["radius"][::2]):
            raise ValueError("Cowling fluid grids must be exactly nested")
        output[str(coarse)+"_to_"+str(fine)] = {key: float(np.max(abs(kernels[coarse][key]-kernels[fine][key][::2]))) for key in keys}
    return output


def prepare_kernels(report):
    started = perf_counter()
    shared = preparation(SETTINGS, OPTIONS)
    save_shared(shared, report)
    kernels = {count: make_kernel(shared, count, report) for count in NODES}
    report["nested_background_maximum_differences"] = nested_background_check(kernels)
    report["preparation_seconds"] = perf_counter()-started
    del shared
    gc.collect()
    save_json(NAME, report)
    print("shared background prepared", report["preparation_seconds"], flush=True)
    return kernels


def sparse_operator(kernel, pattern):
    settings = SETTINGS | {"nodes": len(kernel["radius"])}
    work = evolution_operator(kernel, settings, PATTERNS[pattern])
    digest = {"fluid_operator_sha256": operator_digest(work), "assembled_fluid_operator_sha256": assembled_operator_digest(work)}
    sparse = csr_array(work["matrix"])
    vector = np.exp(1j*.173*np.arange(len(work["forcing"])))
    dense_product, sparse_product = work["matrix"]@vector, sparse@vector
    relative = float(np.max(abs(dense_product-sparse_product))/max(np.max(abs(dense_product)), 1e-30))
    if relative > 1e-13 or not np.array_equal(work["matrix"], sparse.toarray()):
        raise ValueError("CSR conversion changed the assembled Cowling operator")
    digest["csr_conversion"] = {"matrix_entries_identical": True, "complex_matvec_relative_difference": relative,
                                 "nonzeros": int(sparse.nnz), "dimension": len(vector), "coefficient_truncation": False}
    work["matrix"] = sparse
    return work, digest


def save_case(name, data, work, record):
    arrays = {"radius": data["radius"], "time_myr": data["time"], "states": data["states"]}
    history = amplitude_history(data["states"], work)
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays, **history)
    record["arrays_sha256"] = file_digest(OUTPUT/(name+".npz"))
    record["peak_amplitudes"] = {key: float(np.max(value)) for key, value in history.items()}
    save_json(name, record)
    data["identity"] = record
    return data


def run_step(work, digest, pattern, step, report):
    count, started = len(work["radius"]), perf_counter()
    name = NAME+"_n"+str(count)+"_"+pattern+("_halfstep" if step == .125 else "")
    times, states = evolve(work, step)
    data = {"name": name, "radius": work["radius"], "time": times, "states": states,
            "fields": unpack_state(states, count)}
    record = digest | {"model": "Cowling_J_equal_zero", "scope": SCOPE, "settings": work["settings"],
                       "pattern_kms_kpc": work["pattern"], "fluid_scheme": SCHEME, "step_myr": step,
                       "kernel": report["kernels"][str(count)], "runtime_seconds": perf_counter()-started,
                       "code_sha256_start": report["code_sha256_start"]}
    data = save_case(name, data, work, record)
    report["cases"][name] = record
    save_json(NAME, report)
    print(name, "seconds", record["runtime_seconds"], "peak S", record["peak_amplitudes"]["max_density_fraction"], flush=True)
    return data


def shared_gate(pair, bounds, until):
    coarse, fine = pair
    mask = (coarse["radius"] >= bounds[0]) & (coarse["radius"] <= bounds[1])
    difference = {key: np.max(abs(value[:, mask]-fine["fields"][key][:, ::2][:, mask]), axis=1)
                  for key, value in coarse["fields"].items()}
    peak = {key: np.max(abs(value[:, ::2][:, mask]), axis=1) for key, value in fine["fields"].items()}
    return horizon_record({"time": coarse["time"], "difference": difference, "peak": peak}, until)


def spatial_region(pair, reconstructed, bounds, until):
    output = analyze_region(pair, reconstructed, bounds, until)
    output["shared_nodes_full_gate"] = shared_gate(pair, bounds, until)
    return output


def spatial_pair(pair):
    if not np.array_equal(pair[0]["time"], pair[1]["time"]):
        raise ValueError("Cowling spatial controls require identical output times")
    reconstructed = reconstructions(pair)
    return {str(int(until)): {region: spatial_region(pair, reconstructed, bounds, until)
                             for region, bounds in REGIONS.items()} for until in HORIZONS}


def temporal_pair(pair):
    cases = [tuple(case[key] for key in ("radius", "time", "fields")) for case in pair]
    return {region: {str(int(until)): horizon_record(compare_region(*cases, bounds), until)
                     for until in HORIZONS} for region, bounds in REGIONS.items()}


def run_pattern(pattern, kernels, report):
    cases = {}
    for count in NODES:
        work, digest = sparse_operator(kernels[count], pattern)
        cases[count] = run_step(work, digest, pattern, .25, report)
    refined = run_step(work, digest, pattern, .125, report)
    report["temporal_comparisons"][pattern] = temporal_pair((cases[NODES[-1]], refined))
    report["spatial_comparisons"][pattern] = {str(coarse)+"_to_"+str(fine): spatial_pair((cases[coarse], cases[fine]))
                                               for coarse, fine in zip(NODES[:-1], NODES[1:])}
    save_json(NAME, report)


def boundary_interpretation():
    return {"prior_error_radius_kpc": .6796875, "coarse129_node_index": 2, "fine257_node_index": 4,
            "stencil_location": "The same radius lies in the129-node second-order boundary closure but the257-node fourth-order interior.",
            "boundary_condition": "S=0 fixes the pressure perturbation. The acoustic SBP energy surface term vanishes; one acoustic condition per edge is consistent. This does not identify a galactic boundary.",
            "natural_reconstruction": "Natural cubic additionally imposes endpoint S''=0 between nodes; this is not implied by S=0. In this Cowling experiment it does not enter the equations because J=0; interpolation methods change postprocessing only.",
            "minimal_next_control": "First establish fixed-domain refinement. Then move only the inner boundary inward, with the same S=0 type, common source and forcing, and verified positive Omega²/kappa². Compare the fixed2..4.5kpc region; do not retune parameters or thresholds.",
            "limitation": "Cowling can isolate fluid truncation; it cannot certify the fully coupled trajectory or prove the observed failure arises only from the boundary."}


def run():
    report = initial_report()
    save_json(NAME, report)
    kernels = prepare_kernels(report)
    for pattern in PATTERNS:
        run_pattern(pattern, kernels, report)
    report["code_sha256_current"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_current"]
    report["boundary_interpretation"] = boundary_interpretation()
    report["status"] = "completed_Cowling_numerical_control"
    save_json(NAME, report)
    print("completed", report["implementation_unchanged_during_run"], flush=True)
    return report


if __name__ == "__main__":
    run()
