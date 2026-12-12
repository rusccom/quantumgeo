"""Independent narrow-source resolution checks for the gas-height receiver."""
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.height_fields import PROJECTION
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.kernel_resolution_controls import direction_values
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.resolution513_controls import (
    compare_profiles, gravity_options, source_arrays, source_variants)
from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import linear_harmonic, prepare_linear
from ngc2403_gravity_response.receiver import prepare_receiver, project_receiver

NAME = "height_narrow_controls"
RADIUS = np.linspace(.5, 12., 513)
TARGETS = {"phi": .001, "dphi": .005}
PAIRS = {"source_refinement": ("candidate", "source_refined"),
         "radial_refinement": ("candidate", "radial_refined"),
         "angular_quadrature": ("candidate", "angular_quadrature"),
         "angular_truncation": ("angular_quadrature", "angular_degree"),
         "height_quadrature": ("candidate", "receiver_refined")}


def directions():
    all_values = direction_values(RADIUS)
    return {name: all_values[name] for name in ("inner_edge", "outer_edge", "nyquist")}


def receiver_radius():
    regular = np.linspace(.5, 12., 4601)
    return np.unique(np.r_[regular, RADIUS, (RADIUS[1:]+RADIUS[:-1])/2, 2., 4.5])


def grid_cases():
    return {"candidate": {"source": "candidate", "gravity": gravity_options(.0025)},
            "source_refined": {"source": "refined", "gravity": gravity_options(.0025)},
            "radial_refined": {"source": "candidate", "gravity": gravity_options(.00125)},
            "angular_quadrature": {"source": "candidate", "gravity": gravity_options(.0025, 512, 1536)},
            "angular_degree": {"source": "candidate", "gravity": gravity_options(.0025, 768, 1536)}}


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("ngc2403_evolution_check/height_narrow_controls.py",
             "ngc2403_evolution_check/resolution513_controls.py",
             "ngc2403_evolution_check/kernel_resolution_controls.py")
    return implementation_hashes() | {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def sampled_directions(sources):
    return {variant: {name: source_direction(values, {"source": source, "radius": RADIUS})
                      for name, values in directions().items()} for variant, source in sources.items()}


def prepare(source, options):
    zero = np.zeros_like(source["radius_kpc"], complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    return prepare_linear(prepare_background(axis, options)), zero


def harmonic_fields(prepared, inputs, zero):
    fields = {}
    for name, values in inputs.items():
        started = perf_counter()
        fields[name] = linear_harmonic(prepared, zero, values)
        print("harmonic", name, round(perf_counter()-started, 2), flush=True)
    return fields


def projected_profiles(prepared, fields, radius, order):
    output = {name: {key: [] for key in ("phi", "dphi")} for name in fields}
    for start in range(0, len(radius), 128):
        receiver = prepare_receiver(prepared["radius_kpc"], prepared["bases"][2],
                                    radius[start:start+128], prepared["source"]["gas_height_kpc"], order)
        for name, harmonic in fields.items():
            calculated = project_receiver(harmonic, receiver)
            for key, value in (("phi", "potential"), ("dphi", "first")):
                output[name][key].append(calculated[value])
    return {name: {key: np.concatenate(parts) for key, parts in values.items()} for name, values in output.items()}


def evaluate_grid(name, source, chosen, context):
    radius, inputs = context
    started = perf_counter()
    prepared, zero = prepare(source, chosen["gravity"])
    print("prepared", name, len(prepared["radius_kpc"]), round(perf_counter()-started, 2), flush=True)
    fields = harmonic_fields(prepared, inputs, zero)
    profiles = {name: projected_profiles(prepared, fields, radius, 64)}
    if name == "candidate":
        profiles["receiver_refined"] = projected_profiles(prepared, fields, radius, 128)
    record = {"gravity": prepared["options"], "actual_radial_nodes": len(prepared["radius_kpc"]),
              "derived_source_sha256": source_digest(source), "receiver_order": 64,
              "runtime_seconds": perf_counter()-started, "projection": PROJECTION}
    del fields, prepared
    gc.collect()
    return record, profiles


def initial_report(original, source_records):
    return {"status": "in_progress", "source_sha256": original["source_sha256"], "metadata_sha256": original["metadata_sha256"],
            "sources": source_records, "fluid_nodes": 513, "fluid_spacing_kpc": float(RADIUS[1]-RADIUS[0]),
            "projection": PROJECTION, "receiver_height_kpc": original["gas_height_kpc"], "receiver_order_candidate": 64,
            "receiver_dense_spacing_kpc": .0025, "prespecified_targets": TARGETS,
            "code_sha256_start": code_hashes(), "grids": {}, "comparisons": {},
            "directions": {"inner_edge_radius_kpc": float(RADIUS[1]), "outer_edge_radius_kpc": float(RADIUS[-2]),
                           "nyquist": "sin^2(pi*x)*(-1)^j, endpoints zero, a stress direction rather than a resolved physical wave."},
            "comparison_norm": "Maximum absolute difference divided by the refined peak, separately over whole .5..12 and selected2..4.5 kpc. Both Phi<=0.001 and cylindrical dPhi/dR<=0.005 must pass in both regions.",
            "source_representation": "Natural cubic on513 gas nodes, sampled on each independently refined source grid, followed by the actual runtime clamped gas-ratio cubic. Underlying monopoles, stellar shape and heights remain unchanged.",
            "height_quadrature_scope": "Candidate64 and reference128 receivers use exactly the same three candidate3D harmonic responses. Other changes keep receiver64. Production projection uses the fixed gas sech^2 height and the cylindrical radial plus angular derivative.",
            "all_direction_operator_convergence_established": False, "physical_hypothesis_validated": False,
            "scope": "Independent height-projected narrow-direction controls. Previous midplane controls are not inherited; no operator-norm, temporal, fluid-grid, energy-conservation or galaxy-validation claim."}


def update_comparisons(report, profiles, radius):
    for name, (coarse, fine) in PAIRS.items():
        if coarse in profiles and fine in profiles:
            report["comparisons"][name] = compare_profiles(profiles[coarse], profiles[fine], radius)
    report["code_sha256_at_save"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_at_save"]


def save_report(report, profiles, sources, context):
    radius, inputs = context
    arrays = source_arrays(sources) | {"fluid_radius_kpc": RADIUS, "receiver_kpc": radius}
    arrays.update({"input__"+name: values for name, values in directions().items()})
    arrays.update({variant+"__gas_direction__"+name: values for variant, cases in inputs.items() for name, values in cases.items()})
    arrays.update({grid+"__"+name+"__"+key: values for grid, cases in profiles.items()
                   for name, fields in cases.items() for key, values in fields.items()})
    path = OUTPUT/(NAME+".npz")
    np.savez_compressed(path, **arrays)
    report["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def finalize(report):
    passed = len(report["comparisons"]) == len(PAIRS) and all(row["passes_requested_directions"] for row in report["comparisons"].values())
    report["passes_requested_controls"] = passed and report["implementation_unchanged_during_run"]
    report["status"] = "completed_height_projected_narrow_controls"
    report["accepted_candidate"] = {"source_spacing_kpc": .0015625, "receiver_order": 64,
                                    "gravity": gravity_options(.0025), "projection": PROJECTION} if report["passes_requested_controls"] else None


def run():
    original = load_source()
    sources, source_records = source_variants(original)
    radius, inputs = receiver_radius(), sampled_directions(sources)
    report, profiles = initial_report(original, source_records), {}
    for name, chosen in grid_cases().items():
        source = sources[chosen["source"]]
        report["grids"][name], calculated = evaluate_grid(name, source, chosen, (radius, inputs[chosen["source"]]))
        profiles.update(calculated)
        update_comparisons(report, profiles, radius)
        save_report(report, profiles, sources, (radius, inputs))
        print(name, {key: value["maximum_relative_difference"] for key, value in report["comparisons"].items()}, flush=True)
    finalize(report)
    save_report(report, profiles, sources, (radius, inputs))
    print("completed", report["passes_requested_controls"], flush=True)
    return report


if __name__ == "__main__":
    run()
