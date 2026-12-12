"""Independent edge and oscillatory directions for radial and angular quadrature."""
import gc
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import ramp, unpack_state
from ngc2403_evolution_check.gravity_convergence import prepare_grid
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source
from ngc2403_gravity_response.linear import linear_response

TARGET = {"phi": .001, "dphi": .005}
NAME = "kernel_resolution_controls"
FILES = ("gqumond_disk_check/multipoles.py", "ngc2403_gravity_response/radial_grid.py",
         "ngc2403_gravity_response/newtonian.py", "ngc2403_gravity_response/weak.py",
         "ngc2403_gravity_response/linear.py", "ngc2403_gravity_response/solver.py",
         "ngc2403_evolution_check/kernel.py", "ngc2403_evolution_check/source_sampling.py",
         "ngc2403_evolution_check/kernel_resolution_controls.py")


def code_hashes():
    return {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in FILES}


def options(step, degree=512, angular=768):
    return {"radial_count": 1801, "max_degree": degree, "angular_count": angular,
            "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": step}}


def grid_cases():
    return {"radial01": options(.01), "radial005": options(.005), "radial0025": options(.0025),
            "angular_quadrature": options(.005, 512, 1536),
            "angular_degree": options(.005, 768, 1536)}


def direction_values(radius):
    count = len(radius)
    x = (radius-radius[0])/(radius[-1]-radius[0])
    envelope = np.sin(np.pi*x)**2
    inner, outer = np.zeros(count, complex), np.zeros(count, complex)
    inner[1], outer[-2] = 1., 1.
    oscillator = envelope*np.exp(.5j*np.pi*np.arange(count))
    nyquist = envelope*(-1.)**np.arange(count)
    values = {"inner_edge": inner, "outer_edge": outer, "oscillator4cells": oscillator, "nyquist": nyquist}
    for value in values.values():
        value[[0, -1]] = 0
    return values


def source_cases(source):
    radius = np.linspace(.5, 12., 257)
    values = direction_values(radius)
    context = {"source": source, "radius": radius}
    return {name: {"values": value, "gas": source_direction(value, context), "star": np.zeros_like(source["radius_kpc"], complex),
                   "radius": radius, "source_radius": source["radius_kpc"]}
            for name, value in values.items()}


def receiver_grid(cases):
    radius = next(iter(cases.values()))["radius"]
    dense = np.linspace(radius[0], radius[-1], 4601)
    return np.unique(np.r_[dense, radius, (radius[1:]+radius[:-1])/2, 2., 4.5])


def sampled_response(prepared, case, receiver):
    field = linear_response(prepared, case["star"], case["gas"])
    potential = CubicSpline(prepared["radius_kpc"], field["phi2_kms2"])
    force = CubicSpline(prepared["radius_kpc"], field["dphi2_kms2_kpc"])(receiver)
    consistency = np.max(abs(potential(receiver, 1)-force))/max(np.max(abs(force)), 1e-30)
    return {"phi": potential(receiver), "dphi": force}, float(consistency)


def evaluate_grid(chosen, source, cases, receiver):
    started = perf_counter()
    prepared = prepare_grid(source, chosen)
    print("prepared", chosen, len(prepared["radius_kpc"]), round(perf_counter()-started, 2), flush=True)
    profiles, consistency = {}, {}
    for name, case in cases.items():
        before = perf_counter()
        profiles[name], consistency[name] = sampled_response(prepared, case, receiver)
        print("direction", name, "seconds", round(perf_counter()-before, 2), flush=True)
    record = {"options": chosen, "actual_radial_nodes": len(prepared["radius_kpc"]),
              "runtime_seconds": perf_counter()-started, "potential_derivative_internal_consistency": consistency,
              "consistency_scope": "Derivative of interpolated potential versus separately evaluated analytic force; an internal check, not an independent reference."}
    del prepared
    gc.collect()
    return record, profiles


def difference(first, second, radius, mask):
    error = abs(second[mask]-first[mask])
    peak = float(np.max(abs(second[mask])))
    return {"maximum_absolute_difference": float(np.max(error)), "refined_peak_absolute": peak,
            "difference_over_refined_peak": float(np.max(error)/max(peak, 1e-30)),
            "maximum_difference_radius_kpc": float(radius[mask][np.argmax(error)])}


def compare_case(first, second, radius):
    step = (12.-.5)/256
    masks = {"whole": np.ones(len(radius), bool), "selected": (radius >= 2.) & (radius <= 4.5),
             "inner_edge_window": radius <= .5+4*step, "outer_edge_window": radius >= 12.-4*step}
    regions = {region: {key: difference(first[key], second[key], radius, mask) for key in TARGET}
               for region, mask in masks.items()}
    passed = all(regions[region][key]["difference_over_refined_peak"] <= TARGET[key]
                 for region in ("whole", "selected") for key in TARGET)
    return {"regions": regions, "passes_targets_whole_and_selected": passed}


def compare_profiles(first, second, receiver):
    cases = {name: compare_case(first[name], values, receiver) for name, values in second.items()}
    return {"directions": cases, "passes_requested_directions": all(row["passes_targets_whole_and_selected"] for row in cases.values()),
            "scope": "Requested directions only; not all-direction operator convergence or a time-evolution accuracy certificate."}


def initial_report(source, cases):
    step = (12.-.5)/256
    descriptions = {"inner_edge": "First interior cardinal source; R=.544921875kpc.",
                    "outer_edge": "Last interior cardinal source; R=11.955078125kpc.",
                    "oscillator4cells": "sin²(pi*x) exp(i*pi*j/2), wavelength4 fluid cells, complex phase.",
                    "nyquist": "sin²(pi*x)(-1)^j, two-cell stress direction; not claimed physically resolved."}
    return {"status": "in_progress", "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            "code_sha256_start": code_hashes(), "prespecified_targets": TARGET, "directions": descriptions,
            "fluid_spacing_kpc": step, "source_table_spacing_kpc": .025, "normalization": "Unit fractional HI+He perturbation; analytic tangent accepts signed directions.",
            "source_mapping": "Unchanged natural fluid spline -> original .025kpc table -> common clamped gas-ratio spline; source discretization is not refined here.",
            "grids": {}, "comparisons": {}, "all_direction_operator_convergence_established": False,
            "scope": "Independent radial and angular controls. No kernel symmetrization, filtering, changed density profile, or new dynamics."}


def save_artifacts(report, profiles, cases, receiver, name=NAME):
    first = next(iter(cases.values()))
    arrays = {"receiver_kpc": receiver, "fluid_radius_kpc": first["radius"], "source_radius_kpc": first["source_radius"]}
    arrays.update({"input_"+name: case["values"] for name, case in cases.items()})
    arrays.update({"gas_source_"+name: case["gas"] for name, case in cases.items()})
    arrays.update({"star_source_"+name: case["star"] for name, case in cases.items()})
    arrays.update({grid+"__"+name+"__"+key: value for grid, results in profiles.items()
                   for name, fields in results.items() for key, value in fields.items()})
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays)
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def comparison_pair(name):
    return {"radial005": "radial01", "radial0025": "radial005", "angular_quadrature": "radial005",
            "angular_degree": "angular_quadrature"}.get(name)


def run():
    source = load_source()
    cases = source_cases(source)
    receiver = receiver_grid(cases)
    report, profiles = initial_report(source, cases), {}
    for name, chosen in grid_cases().items():
        selected = cases if name.startswith("radial") else {key: cases[key] for key in ("outer_edge", "oscillator4cells")}
        report["grids"][name], profiles[name] = evaluate_grid(chosen, source, selected, receiver)
        previous = comparison_pair(name)
        if previous:
            report["comparisons"][previous+"_to_"+name] = compare_profiles(profiles[previous], profiles[name], receiver)
        report["code_sha256_current"] = code_hashes()
        report["status"] = "completed_requested_direction_controls" if name == "angular_degree" else "in_progress"
        save_artifacts(report, profiles, cases, receiver)
    print(json.dumps({name: value["passes_requested_directions"] for name, value in report["comparisons"].items()}), flush=True)
    return report


def snapshot_control(source, cases):
    path = OUTPUT/"evolution_n257_outer12p0_tw_sensitivity.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["source_sha256"] != source["source_sha256"]:
        raise ValueError("The saved smooth snapshot uses a different observed source")
    with np.load(path) as saved:
        index = np.flatnonzero(np.isclose(saved["time_myr"], 300., atol=1e-10, rtol=0.))
        if len(index) != 1:
            raise ValueError("Exactly one300Myr snapshot is required")
        radius, state = saved["radius"], saved["states"][index[0]]
    density = unpack_state(state, len(radius))["S"]
    strength = metadata["settings"]["stellar_strength"]*ramp(300., metadata["settings"]["ramp_myr"])
    cases["smooth_TW300"] = {"values": density, "radius": radius, "source_radius": source["radius_kpc"],
                             "gas": source_direction(density, {"source": source, "radius": radius}),
                             "star": strength*source["star_surface2_msun_pc2"]}
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "stellar_strength": strength, "time_myr": 300., "scope": "Existing artificial weak combined star+gas snapshot; not an identified observed mode."}


def source_grid_report(source, checks, snapshot):
    return {"status": "in_progress", "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            "source_grid_spacing_kpc": [.025, .0125], "continuous_source_invariance": checks,
            "snapshot": snapshot, "gravity": options(.005), "code_sha256_start": code_hashes(),
            "prespecified_targets": TARGET, "grids": {}, "comparisons": {},
            "source_representation": "The same natural257-node fluid cubic is sampled anew on each source grid, then the existing clamped ratio spline is used. This refines the intermediate representation; it does not freeze the old gas ratio interpolant.",
            "scope": "Original continuous Sigma0 and stellar ratio, heights and geometry retained; derived samples are not new observations. Arbitrary directions and one smooth snapshot are reported separately. No primary CSV or metadata is changed."}


def group_maximum(directions, names, key):
    return max(directions[name]["regions"][region][key]["difference_over_refined_peak"]
               for name in names for region in ("whole", "selected"))


def source_grid_groups(comparison):
    directions = comparison["directions"]
    groups = {"arbitrary_directions": [name for name in directions if name != "smooth_TW300"], "smooth_snapshot": ["smooth_TW300"]}
    return {group: {"directions": names, "passes_targets": all(directions[name]["passes_targets_whole_and_selected"] for name in names),
                    "maximum_relative_difference": {key: group_maximum(directions, names, key) for key in TARGET}}
            for group, names in groups.items()}


def run_source_grid():
    source = load_source()
    if not np.array_equal(source["gas_hi_surface0_msun_pc2"], source["gas_surface0_msun_pc2"]) or np.any(source["gas_h2_surface0_msun_pc2"]):
        raise ValueError("This nested-source control requires the saved HI-only gas source")
    refined, checks = resampled_source(source, .0125)
    cases = {"original": source_cases(source), "refined": source_cases(refined)}
    snapshot = snapshot_control(source, cases["original"])
    snapshot_control(refined, cases["refined"])
    receiver = receiver_grid(cases["original"])
    report, profiles = source_grid_report(source, checks, snapshot), {}
    for name, selected in (("original", source), ("refined", refined)):
        report["grids"][name], profiles[name] = evaluate_grid(options(.005), selected, cases[name], receiver)
        save_artifacts(report, profiles, cases[name], receiver, "kernel_source_grid_controls")
    report["comparisons"] = compare_profiles(profiles["original"], profiles["refined"], receiver)
    report["group_summary"] = source_grid_groups(report["comparisons"])
    report["status"], report["code_sha256_current"] = "completed_source_representation_controls", code_hashes()
    save_artifacts(report, profiles, cases["refined"], receiver, "kernel_source_grid_controls")
    print(json.dumps(report["comparisons"], indent=2), flush=True)
    return report


def source_series_inputs(spacings):
    source, variants, cases, checks = load_source(), {}, {}, {}
    for spacing in spacings:
        name = "source"+str(spacing).replace(".", "p")
        variants[name], checks[name] = resampled_source(source, spacing)
        cases[name] = source_cases(variants[name])
        snapshot = snapshot_control(variants[name], cases[name])
    report = source_grid_report(source, checks, snapshot)
    report["source_grid_spacing_kpc"] = list(spacings)
    return variants, cases, report


def run_source_series(spacings=(.0125, .00625, .003125), artifact="kernel_source_grid_refinement"):
    variants, cases, report = source_series_inputs(spacings)
    receiver, profiles, previous = receiver_grid(next(iter(cases.values()))), {}, None
    for name, source in variants.items():
        report["grids"][name], profiles[name] = evaluate_grid(options(.005), source, cases[name], receiver)
        if previous:
            pair = previous+"_to_"+name
            report["comparisons"][pair] = compare_profiles(profiles[previous], profiles[name], receiver)
            report["comparisons"][pair]["group_summary"] = source_grid_groups(report["comparisons"][pair])
            print(pair, json.dumps(report["comparisons"][pair]["group_summary"]), flush=True)
        previous = name
        report["code_sha256_current"] = code_hashes()
        save_artifacts(report, profiles, cases[name], receiver, artifact)
    report["status"] = "completed_source_representation_refinement"
    save_artifacts(report, profiles, cases[name], receiver, artifact)
    return report


def run_fine_source_gravity(spacing=.003125):
    original = load_source()
    source, checks = resampled_source(original, spacing)
    cases = {name: case for name, case in source_cases(source).items() if name != "oscillator4cells"}
    receiver, profiles = receiver_grid(cases), {}
    report = source_grid_report(original, checks, {})
    report["source_grid_spacing_kpc"], report["radial_spacing_kpc"] = [spacing], [.005, .0025]
    report["scope"] += " Fixed fine source; radial quadrature, angular quadrature and angular truncation varied independently for both edge directions and Nyquist."
    for name, chosen in ((key, value) for key, value in grid_cases().items() if key != "radial01"):
        report["grids"][name], profiles[name] = evaluate_grid(chosen, source, cases, receiver)
        save_artifacts(report, profiles, cases, receiver, "kernel_fine_source_gravity")
    pairs = (("radial005", "radial0025"), ("radial005", "angular_quadrature"), ("angular_quadrature", "angular_degree"))
    report["comparisons"] = {first+"_to_"+second: compare_profiles(profiles[first], profiles[second], receiver) for first, second in pairs}
    report["status"], report["code_sha256_current"] = "completed_fine_source_gravity_controls", code_hashes()
    save_artifacts(report, profiles, cases, receiver, "kernel_fine_source_gravity")
    print(json.dumps({key: row["passes_requested_directions"] for key, row in report["comparisons"].items()}), flush=True)
    return report


if __name__ == "__main__":
    commands = {"source_grid": run_source_grid, "source_refinement": run_source_series, "fine_source_gravity": run_fine_source_gravity}
    commands["source_fine"] = lambda: run_source_series((.003125, .0015625), "kernel_source_grid_fine_refinement")
    commands["source_finest"] = lambda: run_source_series((.0015625, .00078125), "kernel_source_grid_finest_refinement")
    commands[sys.argv[1]]() if len(sys.argv) > 1 else run()
