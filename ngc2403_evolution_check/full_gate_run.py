"""Full-action residual screens of existing linear evolution snapshots."""
import hashlib
import json
import sys
from time import perf_counter
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import SCHEME, evolution_operator, ramp, unpack_state, validate_operator
from ngc2403_evolution_check.full_equations import (
    amplitude_report, evaluation_radius, gravity_expansion_report, gravity_gradient_error, region_residuals,
    sample_candidate, sbp_linear_residual,
)
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.height_fields import (
    averaged_background, averaged_full, averaged_tangent, receiver_for)
from ngc2403_evolution_check.quadrature_summary import validate_evolution_record
from ngc2403_evolution_check.run import PATTERNS, load_kernel
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import prepare_linear
from ngc2403_gravity_response.solver import solve_response
from ngc2403_response_check.background import make_background


def write_report(name, report):
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def validate_spatial_metadata(saved, current):
    if any(current[key] != value for key, value in saved.items() if key != "name"):
        raise ValueError("Spatial summary input metadata no longer matches its current artifact")


def spatial_kernel_records(report):
    kernels = {}
    if set(report["kernels"]) != {"coarse", "fine"}:
        raise ValueError("Spatial summary must identify both compared kernels")
    for grid, saved in report["kernels"].items():
        _, current = load_kernel(saved["name"])
        validate_spatial_metadata(saved, current)
        kernels[grid] = current | {"name": saved["name"]}
    return kernels


def validate_spatial_run(saved, current, kernel, actual, pattern):
    validate_spatial_metadata(saved, current)
    if actual != saved["arrays_sha256"]:
        raise ValueError("Spatial summary trajectory arrays no longer match their recorded identity")
    if current["kernel"] != kernel["name"] or current["kernel_npz_sha256"] != kernel["arrays_sha256"]:
        raise ValueError("Spatial summary trajectory refers to a different kernel")
    if current["projection"] != kernel["projection"] or current["fluid_scheme"] != SCHEME:
        raise ValueError("Spatial summary trajectory projection or fluid scheme differs")
    expected = kernel["name"].replace("kernel", "evolution")+"_"+pattern+"_sbp42"
    if saved["name"] != expected or current["pattern_kms_kpc"] != PATTERNS[pattern]:
        raise ValueError("Spatial summary trajectory refers to a different pattern")


def validate_spatial_inputs(report):
    if set(report["inputs"]) != set(PATTERNS) or set(report["new_fluid_spatial_comparison"]) != set(PATTERNS):
        raise ValueError("Spatial summary must cover every declared pattern")
    kernels = spatial_kernel_records(report)
    for pattern, cases in report["inputs"].items():
        if set(cases) != set(kernels):
            raise ValueError("Spatial summary must bind both trajectories for every pattern")
        for grid, saved in cases.items():
            path = OUTPUT/(saved["name"]+".npz")
            current = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            validate_spatial_run(saved, current, kernels[grid], actual, pattern)


def spatial_status(kernel_name):
    path = OUTPUT/"height_spatial_summary.json"
    if not path.exists():
        return {"available": False, "whole_domain_prediction_validated": False}
    report = json.loads(path.read_text(encoding="utf-8"))
    if kernel_name not in [row["name"] for row in report["kernels"].values()]:
        return {"available": False, "whole_domain_prediction_validated": False}
    if report["primary_scheme"] != SCHEME:
        raise ValueError("Spatial summary refers to a different fluid scheme")
    validate_spatial_inputs(report)
    comparisons = report["new_fluid_spatial_comparison"]
    passed = all(row["passes_weak_control_target"] for case in comparisons.values() for row in case["whole_domain"])
    return {"available": True, "report_file": path.name, "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "whole_domain_prediction_validated": passed,
            "scope": "Passing a full-equation residual screen cannot override failed spatial convergence; selected-region time horizons are reported separately."}


def preparation(kernel_name):
    kernel, metadata = load_kernel(kernel_name)
    if metadata["settings"]["mode"] != 2:
        raise ValueError("The full-action harmonic residual gate supports only m=2")
    source, _ = resampled_source(load_source(), metadata["settings"]["source_spacing_kpc"])
    zero = np.zeros_like(source["radius_kpc"], dtype=complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    prepared = prepare_linear(prepare_background(axis, metadata["gravity"]))
    context = {"prepared": prepared, "source": source, "settings": metadata["settings"]}
    axis_field = averaged_background(context)
    return {"kernel_name": kernel_name, "kernel": kernel, "metadata": metadata, "source": source,
            "prepared": prepared, "axis_field": axis_field, "started": perf_counter()}


def case_context(shared, metadata, factor):
    settings = metadata["settings"] | {"stellar_strength": factor*metadata["settings"]["stellar_strength"]}
    work = evolution_operator(shared["kernel"], settings, metadata["pattern_kms_kpc"])
    background = make_background(shared["source"], shared["axis_field"], settings)
    return shared | {"work": work, "background": background, "factor": factor}


def measured_factor(metadata):
    strength = metadata["settings"]["stellar_strength"]
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Rescaling to the measured source requires positive saved stellar strength")
    return 1/strength


def selected_index(saved, factor):
    failed = (factor*saved["max_density_fraction"] > .3) | (factor*saved["max_velocity_fraction"] > .2)
    indices = np.flatnonzero(failed)
    first = int(indices[0]) if len(indices) else len(failed)
    last = max(0, first-1)
    bracket = saved["time_myr"][[last, first]].tolist() if first < len(failed) else None
    crossed = {} if first == len(failed) else {"density": bool(factor*saved["max_density_fraction"][first] > .3),
                                              "velocity": bool(factor*saved["max_velocity_fraction"][first] > .2)}
    return last, {"first_amplitude_failure_bracket_myr": bracket,
                  "first_failed_amplitude_criteria": crossed,
                  "selected_time_myr": float(saved["time_myr"][last]),
                  "scope": "Last saved sample before the first nodal amplitude failure; not a sufficient nonlinear-validity time."}


def instantaneous_fields(time, state, context):
    source, work, prepared = context["source"], context["work"], context["prepared"]
    values = unpack_state(state, len(work["radius"]))
    strength = work["settings"]["stellar_strength"]*ramp(time, work["settings"]["ramp_myr"])
    star = strength*source["star_surface2_msun_pc2"]
    gas = source_direction(values["S"], {"source": source, "radius": work["radius"]})
    full_prepared = prepared | {"source": source | {"star_surface2_msun_pc2": star}}
    receiving = {"prepared": prepared, "source": source, "settings": work["settings"],
                 "radius": context["axis_field"]["radius_kpc"]}
    receiving["receiver"] = receiver_for(receiving, 2, receiving["radius"])
    full = averaged_full(solve_response(full_prepared, gas2=gas, parameters={"azimuth_count": 32}), receiving, receiving["radius"])
    tangent = averaged_tangent(star, gas, receiving)
    linear = context["axis_field"] | tangent
    linear = linear | {key: np.zeros_like(tangent["phi2_kms2"]) for key in ("phi4_kms2", "dphi4_kms2_kpc")}
    return {"full": full, "linear": linear, "gas2": gas, "star2": star, "instantaneous_stellar_strength": float(strength)}


def field_arrays(fields, state, time, context):
    keys = ("radius_kpc", "g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")
    arrays = {prefix+"_"+key: fields[prefix][key] for prefix in ("full", "linear") for key in keys}
    return arrays | {"state": state, "time_myr": time, "radius": context["work"]["radius"],
                    "source_radius_kpc": context["source"]["radius_kpc"], "gas2": fields["gas2"], "star2": fields["star2"]}


def gate_record(amplitude, residuals):
    total = residuals["whole_domain"]["full_total"]
    euler = total["max_euler_over_full_monopole_force"]
    continuity = total["max_log_continuity_over_omega"]
    return {"passes_amplitude_gate": amplitude["passes_amplitude_gate"],
            "passes_full_equation_residual_screen": bool(euler <= .1 and continuity <= .1),
            "passes_both_screens": bool(amplitude["passes_amplitude_gate"] and euler <= .1 and continuity <= .1),
            "euler_threshold": .1, "log_continuity_threshold": .1, "is_nonlinear_solution": False,
            "scope": "Necessary screens of a linear candidate, not numerical convergence, nonlinear closure or observational validation."}


def evaluate_snapshot(time, state, context):
    nodes = context["work"]["radius"]
    radius = evaluation_radius(nodes)
    data = sample_candidate(time, state, context, radius)
    amplitude = amplitude_report(data)
    if not amplitude["positive_density"]:
        raise ValueError("Cannot evaluate logarithmic Euler pressure with nonpositive density")
    fields = instantaneous_fields(time, state, context)
    residuals = region_residuals(data, fields)
    report = {"time_myr": float(time), "amplitudes": amplitude, "residuals": residuals,
              "sbp_linear_closure": sbp_linear_residual(time, state, context),
              "source_expansion_error": gravity_expansion_report(fields, data),
              "gravity_gradient_discretization": gravity_gradient_error(time, state, context, fields),
              "instantaneous_stellar_strength": fields["instantaneous_stellar_strength"],
              "gates": gate_record(amplitude, residuals), "full_action_azimuth_count": 32}
    return report, field_arrays(fields, state, time, context)


def provenance(context, metadata, path):
    return {"kernel": context["kernel_name"], "source_sha256": context["source"]["source_sha256"],
            "metadata_sha256": context["source"]["metadata_sha256"], "run_file": path.name,
            "run_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "settings": context["work"]["settings"],
            "pattern_kms_kpc": metadata["pattern_kms_kpc"], "state_scale_factor": context["factor"],
            "fluid_scheme": SCHEME, "saved_fluid_operator_sha256": metadata["fluid_operator_sha256"],
            "spatial_validation": spatial_status(context["kernel_name"]),
            "spatial_derivative": "Natural CubicSpline through saved state nodes; original analytic background derivatives. SBP closure is reported separately.",
            "time_derivative": "right_hand_side/KMS_KPC_TO_MYR minus i*m*Omega_p times each amplitude, at fixed inertial theta.",
            "ramp_scope": "The applicability times depend on this prescribed 50Myr smooth ramp and zero initial perturbation; they are not measured galaxy ages or pattern lifetimes.",
            "gravity_scope": "Exact action evaluated on instantaneous m0+m2 sources, projected onto m0,m2,m4. Same prescribed sech² height and source interpolation; higher potential harmonics remain unassessed.",
            "operator_scope": "Checks these saved state directions only, not operator-norm convergence, all-direction kernel accuracy or a global energy identity.",
            "pattern_scope": "Pattern0 and literature-inspired21.3467/30.9965 are conditional sensitivities, not identified measurements of the observed IRAC m2."}


def save_snapshot(name, saved, index, context, metadata):
    time, state = saved["time_myr"][index], context["factor"]*saved["states"][index]
    report, arrays = evaluate_snapshot(time, state, context)
    report = metadata | report
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays)
    write_report(name, report)
    print(name, json.dumps({"time": report["time_myr"], "gates": report["gates"],
                            "full_total": report["residuals"]["whole_domain"]["full_total"]}), flush=True)
    return report


def load_evolution(shared, pattern_name):
    run_name = shared["kernel_name"].replace("kernel", "evolution")+"_"+pattern_name+"_sbp42"
    path = OUTPUT/(run_name+".npz")
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["kernel"] != shared["kernel_name"] or metadata["pattern_kms_kpc"] != PATTERNS[pattern_name]:
        raise ValueError("Saved evolution refers to another kernel or pattern speed")
    with np.load(path) as archive:
        saved = {key: archive[key] for key in archive.files}
    validate_evolution_record(run_name, saved, metadata, SCHEME)
    work = evolution_operator(shared["kernel"], metadata["settings"], metadata["pattern_kms_kpc"])
    validate_operator(metadata, work)
    return run_name, path, metadata, saved


def evaluate_case(shared, pattern_name):
    run_name, path, metadata, saved = load_evolution(shared, pattern_name)
    output = {}
    for label, factor in (("weak300", 1.), ("measured_before_amplitude_failure", measured_factor(metadata))):
        context = case_context(shared, metadata, factor)
        index, selection = selected_index(saved, factor)
        index = len(saved["time_myr"])-1 if label == "weak300" else index
        name = run_name.replace("evolution", "full_gate")+"_"+label
        details = provenance(context, metadata, path) | {"selection": selection}
        output[label] = save_snapshot(name, saved, index, context, details)
        if not output[label]["gates"]["passes_both_screens"] and index > 1:
            output[label+"_earlier"] = save_snapshot(name+"_earlier", saved, index//2, context, details | {"earlier_control": "Half the selected snapshot index; failed latest candidate is retained."})
    return output


def run(kernel_name):
    shared = preparation(kernel_name)
    records = {}
    summary_name = kernel_name.replace("kernel", "full_gate")+"_sbp42_summary"
    for name in PATTERNS:
        records[name] = evaluate_case(shared, name)
        write_report(summary_name, {"status": "complete" if len(records) == len(PATTERNS) else "in_progress",
                                    "kernel": kernel_name, "cases": records, "runtime_seconds": perf_counter()-shared["started"]})
    write_report("full_gate_sbp42_summary", {"status": "complete", "latest_kernel": kernel_name, "fluid_scheme": SCHEME, "cases": records,
                 "grid_reports": sorted(path.name for path in OUTPUT.glob("full_gate_n*_sbp42_summary.json")),
                 "spatial_validation": spatial_status(kernel_name),
                 "scope": "Residual screens only; spatial/time convergence and the prescribed50Myr ramp dependence remain separate. No nonlinear solution is claimed."})
    return records


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "kernel_n257_outer12p0_height")
