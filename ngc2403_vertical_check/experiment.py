"""Cheap scenario selection, full-beam calculations and numerical checks."""
import numpy as np

from ngc2403_forward_check.diagnostics import point_stamps, ring_values
from ngc2403_forward_check.emission import emission_stamps
from ngc2403_forward_check.spectra import evaluate_spectra
from ngc2403_vertical_check.config import SCOPE, scenarios
from ngc2403_vertical_check.diagnostics import compare, summarize
from ngc2403_vertical_check.geometry import cold_midplane, sightlines
from ngc2403_vertical_check.profiles import evaluate


def scenario_result(context, stamps, curve, specification, options):
    name, parameters = specification
    predicted = evaluate(context, stamps, curve, parameters, options)
    direct = cold_midplane(context, sightlines(context), curve)
    return {"scenario": name, "parameters": parameters, "numerics": options,
            **summarize(context, predicted, direct)}, predicted


def point_scan(context):
    stamps, rows = sightlines(context), []
    for name, parameters in scenarios().items():
        for label, curve in context["curves"].items():
            summary, _ = scenario_result(context, stamps, curve, (name, parameters), {"order": 33, "step": .5})
            rows.append(summary | {"curve": label})
        print("Point-ray vertical scenario: " + name, flush=True)
    return rows


def selected_scenarios(rows):
    empirical = [row for row in rows if row["curve"] == "empirical_control"]
    gravity = [row for row in rows if row["curve"] == "fixed_gravity"]
    best_shape = min(empirical, key=lambda row: row["aligned_profile_rms_noise_median"])["scenario"]
    largest_bias = max(gravity, key=lambda row: row["max_abs_ring_bias_kms"])["scenario"]
    return list(dict.fromkeys(["cold_midplane", "cold_finite", "nominal_layers", best_shape, largest_bias]))


def beam_runs(context, latent, selected):
    stamps, rows, arrays = sightlines(context, latent), [], {}
    for name in selected:
        for label, curve in context["curves"].items():
            summary, predicted = scenario_result(context, stamps, curve, (name, scenarios()[name]), {"order": 65, "step": .5})
            rows.append(summary | {"curve": label})
            arrays[label + "/" + name] = predicted
        print("Full-beam vertical scenario: " + name, flush=True)
    return rows, arrays


def exact_thin_check(context, latent, arrays):
    stamps = emission_stamps(context, latent)
    output = []
    for label, curve in context["curves"].items():
        reference = evaluate_spectra(context, stamps, curve, {"width_kms": 10.})
        difference = compare(reference, arrays[label + "/cold_midplane"])
        output.append({"curve": label, **difference,
                       "within_target": difference["max_peak_difference_kms"] < SCOPE["criteria"]["velocity_grid_peak_difference_kms"]})
    return output


def convergence_case(context, stamps, row, baseline):
    curve, name = context["curves"][row["curve"]], row["scenario"]
    z_fine = evaluate(context, stamps, curve, scenarios()[name], {"order": 129, "step": .5})
    finer = evaluate(context, stamps, curve, scenarios()[name], {"order": 129, "step": .25})
    rings = ring_values(context, z_fine["gaussian"])
    ring_change = max(abs(ring["model_c1_kms"] - rings[ring["ring_index"]]["c1_kms"]) for ring in row["rings"])
    velocity = compare(z_fine, finer)
    passed = ring_change < SCOPE["criteria"]["z_ring_difference_kms"]
    passed &= velocity["max_peak_difference_kms"] < SCOPE["criteria"]["velocity_grid_peak_difference_kms"]
    return {"curve": row["curve"], "scenario": name, "comparison": "65z to129z at0.5km/s; separately0.5 to0.25km/s at129z",
            **compare(baseline, z_fine), "max_ring_difference_kms": ring_change,
            "velocity_grid_check": velocity, "within_target": passed}, finer


def convergence(context, latent, rows, arrays):
    targets = [max((row for row in rows if row["curve"] == label), key=lambda row: row["max_abs_ring_bias_kms"])
               for label in context["curves"]]
    stamps, output = sightlines(context, latent), []
    for row in targets:
        key = row["curve"] + "/" + row["scenario"]
        summary, finer = convergence_case(context, stamps, row, arrays[key])
        output.append(summary)
        arrays[key + "/fine"] = finer
        print("Vertical convergence: " + key, flush=True)
    return output
