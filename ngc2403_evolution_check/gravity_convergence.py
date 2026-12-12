"""Compare gravity quadratures for fixed saved time-evolution source directions."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import linear_response, prepare_linear
from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import ramp, unpack_state
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.run import PATTERNS

GRIDS = {"runtime": {"radial_count": 1801, "max_degree": 512, "angular_count": 768},
         "angular_refinement": {"radial_count": 1801, "max_degree": 768, "angular_count": 1024},
         "radial_refinement": {"radial_count": 3001, "max_degree": 512, "angular_count": 768}}
TIMES = (28., 300.)
FIELDS = {"phi2_kms2": "(km/s)^2", "dphi2_kms2_kpc": "(km/s)^2/kpc"}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(path, source):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    kernel_path = OUTPUT/(metadata["kernel"]+".json")
    kernel = json.loads(kernel_path.read_text(encoding="utf-8"))
    if metadata["source_sha256"] != source["source_sha256"]:
        raise ValueError("Snapshot source has changed")
    if any(kernel[key] != source[key] for key in ("source_sha256", "metadata_sha256")):
        raise ValueError("Kernel source or metadata has changed")
    with np.load(path) as archive:
        saved = {key: archive[key] for key in archive.files}
    return {"metadata": metadata, "saved": saved, "file": path.name,
            "run_sha256": file_hash(path), "kernel_report_sha256": file_hash(kernel_path)}


def snapshot_case(run, time, source):
    saved, metadata = run["saved"], run["metadata"]
    matches = np.flatnonzero(np.isclose(saved["time_myr"], time, rtol=0., atol=1e-10))
    if len(matches) != 1:
        raise ValueError("Each requested time must have exactly one saved snapshot")
    index, radius = int(matches[0]), saved["radius"]
    values = unpack_state(saved["states"][index], len(radius))["S"]
    settings = metadata["settings"]
    amplitude = settings["stellar_strength"]*ramp(time, settings["ramp_myr"])
    gas = source_direction(values, {"source": source, "radius": radius})
    provenance = {key: run[key] for key in ("file", "run_sha256", "kernel_report_sha256")}
    return {"radius": radius, "star": amplitude*source["star_surface2_msun_pc2"], "gas": gas,
            "provenance": provenance | {"time_myr": time, "pattern_kms_kpc": metadata["pattern_kms_kpc"],
            "stellar_amplitude": float(amplitude), "state_max_abs_S": float(np.max(abs(values))),
            "max_velocity_component_fraction": float(saved["max_velocity_fraction"][index]),
            "gas_table_max_abs_fraction": float(np.max(abs(gas)/source["gas_hi_surface0_msun_pc2"]))}}


def source_cases(nodes, source):
    cases = {}
    for pattern in PATTERNS:
        path = OUTPUT/("evolution_n"+str(nodes)+"_outer12p0_"+pattern+".npz")
        run = load_run(path, source)
        for time in TIMES:
            cases[pattern+"_t"+str(int(time))] = snapshot_case(run, time, source)
    return cases


def receiver_grid(cases):
    bounds = [case["radius"][[0, -1]] for case in cases.values()]
    if not np.allclose(bounds, bounds[0], rtol=0., atol=1e-12):
        raise ValueError("Snapshots must share the same physical radial interval")
    inner, outer = bounds[0]
    count = int(np.ceil((outer-inner)/.0025))+1
    nodes = np.concatenate([case["radius"] for case in cases.values()])
    return np.unique(np.r_[np.linspace(inner, outer, count), nodes, 2., 4.5])


def prepare_grid(source, options):
    zero = np.zeros_like(source["radius_kpc"], dtype=complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    return prepare_linear(prepare_background(axis, options))


def sample_field(field, radius, receiver):
    return {key: CubicSpline(radius, field[key])(receiver) for key in FIELDS}


def evaluate_grid(name, source, cases, receiver):
    started = perf_counter()
    prepared = prepare_grid(source, GRIDS[name])
    preparation_seconds = perf_counter()-started
    print(name, "prepared", round(preparation_seconds, 1), "seconds", flush=True)
    profiles, elapsed = {}, {}
    for label, case in cases.items():
        before = perf_counter()
        field = linear_response(prepared, case["star"], case["gas"])
        profiles[label] = sample_field(field, prepared["radius_kpc"], receiver)
        elapsed[label] = perf_counter()-before
        print(name, label, round(elapsed[label], 1), "seconds", flush=True)
    timing = {"preparation_seconds": preparation_seconds, "responses_seconds": elapsed,
              "total_seconds": perf_counter()-started, "background_preparations": 1}
    return profiles, timing


def difference_metrics(runtime, reference, radius, mask):
    coarse, fine, selected = runtime[mask], reference[mask], radius[mask]
    difference = abs(coarse-fine)
    peak = float(np.max(abs(fine)))
    maximum = int(np.argmax(difference))
    return {"max_absolute_difference": float(difference[maximum]),
            "max_difference_over_refined_peak": float(difference[maximum]/max(peak, 1e-30)),
            "refined_peak_absolute": peak, "runtime_peak_absolute": float(np.max(abs(coarse))),
            "max_difference_radius_kpc": float(selected[maximum])}


def comparison_profiles(runtime, reference, receiver):
    regions = {"whole_domain": np.ones(len(receiver), bool), "selected_2_to_4p5_kpc": (receiver >= 2.) & (receiver <= 4.5)}
    return {region: {key: difference_metrics(runtime[key], reference[key], receiver, mask)
                     for key in FIELDS} for region, mask in regions.items()}


def compare_all(profiles, receiver):
    runtime = profiles["runtime"]
    return {grid: {case: comparison_profiles(runtime[case], profiles[grid][case], receiver)
                   for case in runtime} for grid in GRIDS if grid != "runtime"}


def report_scope():
    return {"experiment": "Fixed saved source directions only; no BVP or time evolution is rerun.",
            "source": "Combined stellar amplitude strength*ramp(t) times measured source m2 and saved HI density response via the unchanged source_direction interpolation.",
            "derivative": "Compare analytic dphi2 from linear_response, sampled as its own field; no finite-difference derivative of sampled potential.",
            "angular": "Angular refinement changes both maximum harmonic degree and Gaussian angular quadrature, not degree alone.",
            "reference": "Each refined gravity grid is compared with the runtime gravity grid for the identical continuous source and receiver radii.",
            "limits": "Snapshot quadrature differences do not establish time-evolution, fluid spatial or global gravity convergence; boundary closure and linear applicability remain separate.",
            "context7": "Unavailable in tool inventory; existing analytic solver APIs and official SciPy CubicSpline documentation used."}


def result_report(source, cases, receiver, profiles, timing):
    return {"status": "completed", "source_sha256": source["source_sha256"],
            "metadata_sha256": source["metadata_sha256"], "code_sha256": file_hash(Path(__file__)),
            "gravity_grids": GRIDS, "units": FIELDS, "scope": report_scope(),
            "receiver": {"bounds_kpc": receiver[[0, -1]].tolist(), "points": len(receiver),
                         "maximum_spacing_kpc": float(np.max(np.diff(receiver)))},
            "snapshots": {name: case["provenance"] for name, case in cases.items()},
            "runtime_seconds": timing, "comparisons": compare_all(profiles, receiver)}


def run(nodes=257):
    source = load_source()
    cases = source_cases(nodes, source)
    receiver = receiver_grid(cases)
    profiles, timing = {}, {}
    for name in GRIDS:
        profiles[name], timing[name] = evaluate_grid(name, source, cases, receiver)
    report = result_report(source, cases, receiver, profiles, timing)
    (OUTPUT/"gravity_convergence.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("gravity_convergence completed", {name: item["total_seconds"] for name, item in timing.items()}, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 257)
