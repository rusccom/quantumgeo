"""Locate saved SBP42 density errors without changing the convergence gates."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.quadrature_summary import (
    load_arrays, read_json, validate_comparison_inputs, validate_evolution_record)
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.sbp42_summary import case_name

HORIZONS = (20., 100., 300.)
REGIONS = {"whole_domain": (.5, 12.), "selected_region": (2., 4.5)}


def load_case(nodes, pattern):
    name = case_name(nodes, pattern)
    arrays, metadata = load_arrays(name), read_json(name)
    validate_evolution_record(name, arrays, metadata, "SBP(4,2)")
    if metadata["settings"]["nodes"] != nodes or metadata["pattern_kms_kpc"] != PATTERNS[pattern]:
        raise ValueError("The filename does not match the node count or pattern speed")
    fields = unpack_state(arrays["states"], len(arrays["radius"]))
    identity = {key: metadata[key] for key in ("fluid_scheme", "source_sha256", "metadata_sha256",
                "derived_source_sha256", "arrays_sha256", "kernel", "kernel_npz_sha256", "fluid_operator_sha256")}
    return {"name": name, "radius": arrays["radius"], "time": arrays["time_myr"],
            "fields": fields, "identity": identity}


def load_pair(pattern):
    pair = [load_case(nodes, pattern) for nodes in (129, 257)]
    validate_comparison_inputs(pair[0]["name"], pair[1]["name"], True)
    if not np.array_equal(pair[0]["time"], pair[1]["time"]):
        raise ValueError("Only identical saved time samples can be compared")
    if not np.array_equal(pair[0]["radius"], pair[1]["radius"][::2]):
        raise ValueError("The shared-node comparison requires exactly nested nodes")
    return pair


def reconstructions(pair):
    coarse, fine = pair
    radius, density = coarse["radius"], coarse["fields"]["S"]
    output = {name: {"radius": fine["radius"], "fine": fine["fields"]["S"],
                    "coarse": CubicSpline(radius, density, axis=1, bc_type=boundary)(fine["radius"])}
              for name, boundary in (("not_a_knot", "not-a-knot"), ("natural", "natural"))}
    output["shared_nodes"] = {"radius": radius, "fine": fine["fields"]["S"][:, ::2], "coarse": density}
    return output


def localize(data, times, bounds, reference_peak):
    radial = (data["radius"] >= bounds[0]) & (data["radius"] <= bounds[1])
    radius, selected_times = data["radius"][radial], data["time"][times]
    fine, coarse = data["fine"][times][:, radial], data["coarse"][times][:, radial]
    difference = abs(coarse-fine)
    time_index, radial_index = np.unravel_index(np.argmax(difference), difference.shape)
    maximum, peak = float(difference[time_index, radial_index]), float(np.max(abs(fine)))
    relative = maximum/max(reference_peak, 1e-12)
    return {"maximum_absolute_density_error": maximum, "relative_to_full_fine_horizon_peak": relative,
            "relative_to_method_node_horizon_peak": maximum/max(peak, 1e-12),
            "error_time_myr": float(selected_times[time_index]), "error_radius_kpc": float(radius[radial_index]),
            "coarse_abs_S_at_error": float(abs(coarse[time_index, radial_index])),
            "fine_abs_S_at_error": float(abs(fine[time_index, radial_index])),
            "passes_density_2percent_only": relative <= .02, "radial_samples": int(radial.sum())}


def fine_peak(fine, bounds, until):
    times = fine["time"] <= until
    radial = (fine["radius"] >= bounds[0]) & (fine["radius"] <= bounds[1])
    selected = abs(fine["fields"]["S"][times][:, radial])
    time_index, radial_index = np.unravel_index(np.argmax(selected), selected.shape)
    return {"value": float(selected[time_index, radial_index]),
            "time_myr": float(fine["time"][times][time_index]),
            "radius_kpc": float(fine["radius"][radial][radial_index])}


def analyze_region(pair, reconstructions, bounds, until):
    original = [tuple(case[key] for key in ("radius", "time", "fields")) for case in pair]
    gate = horizon_record(compare_region(*original, bounds), until)
    peak = fine_peak(pair[1], bounds, until)
    times = pair[1]["time"] <= until
    methods = {name: localize(data | {"time": pair[1]["time"]}, times, bounds, peak["value"])
               for name, data in reconstructions.items()}
    if not np.isclose(methods["not_a_knot"]["maximum_absolute_density_error"], gate["maximum_difference"]["S"], rtol=1e-12, atol=1e-16):
        raise ValueError("The localization does not reproduce the original density comparison")
    return {"original_gate_unchanged": gate, "full_fine_horizon_density_peak": peak, "methods": methods}


def analyze_case(pattern):
    pair = load_pair(pattern)
    reconstructed = reconstructions(pair)
    return {"pattern_kms_kpc": PATTERNS[pattern],
            "inputs": {str(len(case["radius"])): {"file": case["name"]+".npz", **case["identity"]} for case in pair},
            "horizons": {str(int(until)): {region: analyze_region(pair, reconstructed, bounds, until)
                         for region, bounds in REGIONS.items()} for until in HORIZONS}}


def run():
    report = {"status": "completed", "scheme": "SBP(4,2)", "cases": {name: analyze_case(name) for name in PATTERNS},
              "validation": "Strict quadrature_summary scheme, array/kernel digests, sampled-source identity and common physical settings checks; exact matching times and nested radii.",
              "normalization": "Each region and horizon uses the original fine-grid density peak for every method. Shared-node-only normalization is also reported separately.",
              "scope": "Saved complex density amplitudes, with no phase alignment or amplitude rescaling. Natural spline and shared-node results are sensitivity diagnostics; original velocity/density gates and thresholds are unchanged. No rerun or physical validation.",
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "reproduction": "python -m ngc2403_evolution_check.spatial_error_localization"}
    (OUTPUT/"spatial_error_localization.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print({pattern: {time: data["whole_domain"]["methods"]["shared_nodes"] for time, data in case["horizons"].items()}
           for pattern, case in report["cases"].items()}, flush=True)


if __name__ == "__main__":
    run()
