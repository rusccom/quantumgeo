"""Independent source and gravity resolution controls for a 513-node fluid grid."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ngc2403_evolution_check.config import GRAVITY, OUTPUT
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.kernel_resolution_controls import difference, direction_values, evaluate_grid, options
from ngc2403_evolution_check.provenance import SOURCE_ARRAYS, implementation_hashes, source_digest
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source
from ngc2403_gravity_response.solver import DEFAULT

NAME = "resolution513_controls"
RADIUS = np.linspace(.5, 12., 513)
TARGET = {"phi": .001, "dphi": .005}
ANGULAR_DIRECTIONS = ("inner_edge", "outer_edge", "nyquist")
PAIRS = {"source_refinement": ("candidate", "source_refined"),
         "radial_refinement": ("candidate", "radial_refined"),
         "angular_quadrature": ("candidate", "angular_quadrature"),
         "angular_truncation": ("angular_quadrature", "angular_degree")}


def directions():
    values = direction_values(RADIUS)
    for name, target in (("inner_cardinal", .68), ("outer_cardinal", 10.7)):
        value = np.zeros(len(RADIUS), complex)
        value[np.argmin(abs(RADIUS-target))] = 1.
        values[name] = value
    return values


def receiver_grid():
    dense = np.linspace(RADIUS[0], RADIUS[-1], 18401)
    middle = (RADIUS[1:]+RADIUS[:-1])/2
    return np.unique(np.r_[dense, RADIUS, middle, 2., 4.5])


def gravity_options(step, degree=512, angular=768):
    return DEFAULT | GRAVITY | options(step, degree, angular)


def grid_cases():
    return {"candidate": {"source": "candidate", "gravity": gravity_options(.0025)},
            "source_refined": {"source": "refined", "gravity": gravity_options(.0025)},
            "radial_refined": {"source": "candidate", "gravity": gravity_options(.00125)},
            "angular_quadrature": {"source": "candidate", "gravity": gravity_options(.0025, 512, 1536)},
            "angular_degree": {"source": "candidate", "gravity": gravity_options(.0025, 768, 1536)}}


def source_variants(original):
    sources, records = {}, {}
    for name, spacing in (("candidate", .0015625), ("refined", .00078125)):
        sources[name], checks = resampled_source(original, spacing)
        records[name] = {"spacing_kpc": spacing, "nodes": len(sources[name]["radius_kpc"]),
                         "derived_source_sha256": source_digest(sources[name]), "continuous_source_invariance": checks}
    return sources, records


def source_cases(source, selected):
    context = {"source": source, "radius": RADIUS}
    zero = np.zeros_like(source["radius_kpc"], complex)
    return {name: {"values": value, "gas": source_direction(value, context), "star": zero,
                   "radius": RADIUS, "source_radius": source["radius_kpc"]} for name, value in selected.items()}


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    extra = (Path(__file__).relative_to(root).as_posix(), "ngc2403_evolution_check/kernel_resolution_controls.py",
             "ngc2403_evolution_check/gravity_convergence.py")
    return implementation_hashes() | {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in extra}


def initial_report(original, source_records):
    cardinal = {name: float(RADIUS[np.argmax(abs(value))]) for name, value in directions().items() if "oscillator" not in name and name != "nyquist"}
    return {"status": "in_progress", "source_sha256": original["source_sha256"], "metadata_sha256": original["metadata_sha256"],
            "sources": source_records, "fluid_nodes": 513, "fluid_spacing_kpc": float(RADIUS[1]-RADIUS[0]),
            "prespecified_targets": TARGET, "code_sha256_start": code_hashes(), "grids": {}, "comparisons": {},
            "directions": {"cardinal_radius_kpc": cardinal, "oscillator4cells": "sin²(pi*x) exp(i*pi*j/2), four-cell complex wavelength.",
                           "nyquist": "sin²(pi*x)(-1)^j, two-cell stress direction; not a claimed resolved physical wave.",
                           "normalization": "Unit fractional HI+He perturbations; the analytic tangent permits signed directions."},
            "source_representation": "The same natural513-node fluid cubic is sampled independently on each derived source grid, followed by the single runtime clamped gas-ratio spline. Original Sigma0, stellar ratio, heights and geometry are retained; samples are not new observations.",
            "comparison_norm": "Maximum absolute difference divided by the refined peak in each region; both whole .5..12kpc and selected2..4.5kpc must pass. Edge windows use four513-node cells and are descriptive.",
            "angular_subset": list(ANGULAR_DIRECTIONS), "receiver_dense_spacing_kpc": .000625,
            "all_direction_operator_convergence_established": False,
            "scope": "Specified direction controls of the same physical m2 operator, with source, radial quadrature, angular quadrature and truncation varied separately. No full operator-norm, time-evolution, nonlinear-dynamics or stability validation."}


def region_masks(receiver):
    width = 4*(RADIUS[1]-RADIUS[0])
    return {"whole": np.ones(len(receiver), bool), "selected": (receiver >= 2.) & (receiver <= 4.5),
            "inner_edge_window": receiver <= RADIUS[0]+width, "outer_edge_window": receiver >= RADIUS[-1]-width,
            "inner_cardinal_window": abs(receiver-RADIUS[np.argmin(abs(RADIUS-.68))]) <= width,
            "outer_cardinal_window": abs(receiver-RADIUS[np.argmin(abs(RADIUS-10.7))]) <= width}


def compare_direction(first, second, receiver):
    regions = {name: {key: difference(first[key], second[key], receiver, mask) for key in TARGET}
               for name, mask in region_masks(receiver).items()}
    passed = all(regions[region][key]["difference_over_refined_peak"] <= TARGET[key]
                 for region in ("whole", "selected") for key in TARGET)
    return {"regions": regions, "passes_targets_whole_and_selected": passed}


def maximum_difference(directions, key):
    return max(row["regions"][region][key]["difference_over_refined_peak"]
               for row in directions.values() for region in ("whole", "selected"))


def compare_profiles(first, second, receiver):
    compared = {name: compare_direction(first[name], fields, receiver) for name, fields in second.items()}
    return {"directions": compared, "passes_requested_directions": all(row["passes_targets_whole_and_selected"] for row in compared.values()),
            "maximum_relative_difference": {key: maximum_difference(compared, key) for key in TARGET}}


def update_comparisons(report, profiles, receiver):
    for name, (first, second) in PAIRS.items():
        if first in profiles and second in profiles:
            report["comparisons"][name] = compare_profiles(profiles[first], profiles[second], receiver)
    report["code_sha256_current"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_current"]


def source_arrays(sources):
    arrays = {variant+"__source__"+key: source[key] for variant, source in sources.items() for key in SOURCE_ARRAYS}
    arrays.update({variant+"__source__"+key: np.asarray(source[key]) for variant, source in sources.items()
                   for key in ("star_height_kpc", "gas_height_kpc")})
    return arrays


def save_report(report, profiles, sources, receiver):
    arrays = source_arrays(sources) | {"fluid_radius_kpc": RADIUS, "receiver_kpc": receiver}
    arrays.update({"input__"+name: value for name, value in directions().items()})
    arrays.update({grid+"__"+name+"__"+key: value for grid, cases in profiles.items()
                   for name, fields in cases.items() for key, value in fields.items()})
    path = OUTPUT/(NAME+".npz")
    np.savez_compressed(path, **arrays)
    report["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def completed_status(report):
    comparisons = report["comparisons"]
    passed = len(comparisons) == len(PAIRS) and all(row["passes_requested_directions"] for row in comparisons.values())
    report["passes_requested_controls"] = passed and report["implementation_unchanged_during_run"]
    report["status"] = "completed_513_direction_controls"
    report["accepted_candidate"] = {"source_spacing_kpc": .0015625, "gravity": gravity_options(.0025)} if report["passes_requested_controls"] else None


def run():
    original = load_source()
    sources, source_records = source_variants(original)
    selected, receiver = directions(), receiver_grid()
    report, profiles = initial_report(original, source_records), {}
    for name, chosen in grid_cases().items():
        values = {key: selected[key] for key in ANGULAR_DIRECTIONS} if name.startswith("angular") else selected
        source = sources[chosen["source"]]
        cases = source_cases(source, values)
        report["grids"][name], profiles[name] = evaluate_grid(chosen["gravity"], source, cases, receiver)
        report["grids"][name]["derived_source_sha256"] = source_digest(source)
        update_comparisons(report, profiles, receiver)
        save_report(report, profiles, sources, receiver)
        print(name, {key: row["maximum_relative_difference"] for key, row in report["comparisons"].items()}, flush=True)
    completed_status(report)
    save_report(report, profiles, sources, receiver)
    print("completed", report["passes_requested_controls"], flush=True)
    return report


if __name__ == "__main__":
    run()
