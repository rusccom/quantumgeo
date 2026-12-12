"""Algebra, design identifiability and identically sampled nominal ring summaries."""
import numpy as np

from ngc2403_bisymmetric_check.fitting import augmented_rank
from ngc2403_bisymmetric_check.model import circular_speed, harmonic_profiles, perturbation, radial_basis
from ngc2403_forward_check.diagnostics import ring_values


def algebra_check(context, solution):
    radius, theta = context["radius"], context["theta"]
    profiles = harmonic_profiles(radius, solution, context)
    direct = circular_speed(radius, context) * np.cos(theta) + perturbation(radius, theta, solution)
    harmonic = sum(profiles[name + "_kms"] * function(order * theta)
                   for name, function, order in (("c1", np.cos, 1), ("s1", np.sin, 1),
                                                  ("c3", np.cos, 3), ("s3", np.sin, 3)))
    basis = radial_basis(radius, np.asarray(solution["radial_knots"]))
    return {"max_harmonic_identity_error_kms": float(np.max(np.abs(direct - harmonic))),
            "basis_min": float(basis.min()), "max_partition_unity_error": float(np.max(np.abs(basis.sum(axis=1) - 1)))}


def rank_check(context, operator):
    return {str(phase): augmented_rank(context, operator, phase)
            for phase in (0., .001, .01, .1, 1., 5., 20., 45., 89.9, 90.)}


def ring_comparison(context, predictions):
    observed = ring_values(context, context["observed"])
    fits = {label: ring_values(context, prediction) for label, prediction in predictions.items()}
    rows = []
    for index, data in observed.items():
        row = {"ring_index": index, **data}
        for label, fit in fits.items():
            row[label + "_minus_observed_c1_kms"] = fit[index]["c1_kms"] - data["c1_kms"]
        rows.append(row)
    return rows


def ring_summary(rows):
    keys = [key for key in rows[0] if key.endswith("_minus_observed_c1_kms")]
    selected = [row for row in rows if 2 <= row["radius_kpc"] <= 4]
    return {key: {"all_max_abs": float(max(abs(row[key]) for row in rows)),
                  "r2to4_mean": float(np.mean([row[key] for row in selected])),
                  "r2to4_max_abs": float(max(abs(row[key]) for row in selected))} for key in keys}
