"""Reproducible finite-time controls, not a fit of the observed galaxy."""
import hashlib
import json
import sys
from time import perf_counter
import numpy as np

from ngc2403_gravity_response import load_source
from ngc2403_evolution_check.config import BASE, OUTPUT, SCOPE
from ngc2403_evolution_check.diagnostics import amplitude_history, history_summary, step_comparison
from ngc2403_evolution_check.dynamics import SCHEME, assembled_operator_digest, evolve, evolution_operator, operator_digest
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_evolution_check.height_fields import validate_projection

PATTERNS = {"static": 0., "tw_sensitivity": 21.3467, "offset_sensitivity": 30.9965}


def validate_kernel_runtime(report, current):
    if report["code_sha256_at_save"] != current:
        raise ValueError("Kernel gravity implementation has changed; recompute the physical operator")
    if "derived_from" not in report and report["code_sha256"] != report["code_sha256_at_save"]:
        raise ValueError("Kernel gravity implementation changed during its direct build")


def validate_kernel_chain(name, report):
    current, seen = implementation_hashes(), {name}
    while True:
        validate_kernel_runtime(report, current)
        if "derived_from" not in report:
            return
        parent_name = report["derived_from"]
        if parent_name in seen:
            raise ValueError("Restricted kernel ancestry contains a cycle")
        seen.add(parent_name)
        parent = json.loads((OUTPUT/(parent_name+".json")).read_text(encoding="utf-8"))
        actual = hashlib.sha256((OUTPUT/(parent_name+".npz")).read_bytes()).hexdigest()
        if actual != report["parent_npz_sha256"] or actual != parent["arrays_sha256"]:
            raise ValueError("Restricted kernel parent arrays no longer match their recorded identity")
        report = parent


def load_kernel(name):
    report = json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))
    source = load_source()
    validate_projection(report, source)
    validate_kernel_chain(name, report)
    if any(report[key] != source[key] for key in ("source_sha256", "metadata_sha256")):
        raise ValueError("Kernel source or metadata has changed; recompute the physical operator")
    if not report["validation"]["passes"]:
        raise ValueError("Kernel has not passed complex superposition")
    sampled, _ = resampled_source(source, report["settings"]["source_spacing_kpc"])
    if source_digest(sampled) != report["derived_source_sha256"]:
        raise ValueError("Kernel derived source has changed")
    if hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest() != report["arrays_sha256"]:
        raise ValueError("Kernel arrays do not match their metadata digest")
    with np.load(OUTPUT/(name+".npz")) as saved:
        kernel = {key: saved[key] for key in saved.files}
    return kernel, report


def corotation_brackets(work):
    shifted = work["background"]["omega"]-work["pattern"]
    indices = np.flatnonzero(shifted[:-1]*shifted[1:] <= 0)
    radius = work["radius"]
    return [[float(radius[i]), float(radius[i+1])] for i in indices]


def save_run(name, times, states, context):
    work, report = context
    histories = amplitude_history(states, work)
    np.savez_compressed(OUTPUT/(name+".npz"), radius=work["radius"], time_myr=times, states=states, **histories)
    summary = report | {"arrays_sha256": hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest(),
                        "settings": work["settings"], "pattern_kms_kpc": work["pattern"], "fluid_scheme": SCHEME,
                        "fluid_operator_sha256": operator_digest(work), "assembled_fluid_operator_sha256": assembled_operator_digest(work),
                        "fluid_operator_identity": "Exact equation sources, units, settings, D, H, radius and kernel inputs; assembled BLAS result is diagnostic only.",
                        "corotation_brackets_kpc": corotation_brackets(work), "diagnostics": history_summary(times, states, work), "scope": SCOPE}
    (OUTPUT/(name+".json")).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def run_provenance(kernel_name, report):
    fields = {key: report[key] for key in ("source_sha256", "metadata_sha256", "derived_source_sha256")}
    return fields | {"kernel": kernel_name, "projection": report["projection"],
                     "kernel_npz_sha256": hashlib.sha256((OUTPUT/(kernel_name+".npz")).read_bytes()).hexdigest(),
                     "operator_resolution_established": report["radial_sampling"]["all_direction_operator_convergence_established"]}


def run_case(kernel_name, pattern_name, step=.25, ramp_time=50., tag="_sbp42"):
    kernel, report = load_kernel(kernel_name)
    settings = BASE | report["settings"] | {"ramp_myr": ramp_time}
    work = evolution_operator(kernel, settings, PATTERNS[pattern_name])
    started = perf_counter()
    times, states = evolve(work, step)
    suffix = "" if ramp_time == 50. else "_ramp"+str(ramp_time).replace(".", "p")
    name = kernel_name.replace("kernel", "evolution")+"_"+pattern_name+suffix+tag
    meta = run_provenance(kernel_name, report) | {"step_myr": step}
    summary = save_run(name, times, states, (work, meta))
    refined_times, refined_states = evolve(work, step/2)
    if not np.allclose(times, refined_times, atol=1e-10, rtol=0):
        raise ValueError("Time refinement must compare identical output times")
    summary["time_step_refinement"] = step_comparison(states, refined_states, work["radius"])
    summary["runtime_seconds"] = perf_counter()-started
    (OUTPUT/(name+".json")).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(name, summary["diagnostics"], "seconds", summary["runtime_seconds"], flush=True)
    return summary


if __name__ == "__main__":
    kernel_name = sys.argv[1] if len(sys.argv) > 1 else "kernel_n257_outer12p0_height"
    names = [sys.argv[2]] if len(sys.argv) > 2 else list(PATTERNS)
    for pattern in names:
        run_case(kernel_name, pattern)
