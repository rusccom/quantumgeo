"""Finite phase resolution, radial flexibility and an exact aligned null direction."""
import numpy as np

from ngc2403_bisymmetric_check.fitting import amplitude_record, fit_phase
from ngc2403_bisymmetric_check.model import harmonic_profiles, knot_vector, perturbation
from ngc2403_bisymmetric_check.scan import blocked_cv, complete_scan


def phase_resolution(data, operator, solutions):
    rows = {}
    for cap, solution in solutions.items():
        phases = solution["phase_deg"] + np.arange(-.2, .201, .02)
        fits = [fit_phase(data, operator, phase, {"cap": float(cap)}) for phase in phases]
        best = min(fits, key=lambda item: item["metrics"]["weighted_rss"])
        rows[cap] = {"phase_step_deg": .02, "best_phase_deg": best["phase_deg"],
                     "weighted_rms_kms": best["metrics"]["weighted_rms_kms"],
                     "rss_improvement_over_quarter_degree_grid": solution["metrics"]["weighted_rss"] - best["metrics"]["weighted_rss"]}
    return rows


def flexibility(data, spatial):
    output = {}
    for count in (4, 8):
        operator = (spatial, knot_vector(data["radius"], count))
        solutions, unused = complete_scan(data, operator, (5., 10.))
        output[str(count)] = {"spline_coefficient_count_per_component": count,
                              "fits": {cap: {"phase_deg": fit["phase_deg"], "metrics": fit["metrics"],
                                              "amplitudes": amplitude_record(fit, data)} for cap, fit in solutions.items()},
                              "blocked_cv": blocked_cv(data, operator, (5., 10.))}
    return {"meaning": "Changes radial flexibility, not an independent data test or PDE convergence test.", "records": output}


def aligned_example(data, operator):
    coefficients = np.full(2 * (len(operator[1]) - 4), 5.)
    solution = {"radial_knots": operator[1], "coefficients_kms": coefficients, "phase_deg": 0.}
    radius, theta = data["radius"], data["theta"]
    correction = perturbation(radius, theta, solution)
    profile = harmonic_profiles(radius, solution, data)
    return {"V2t_kms": 5., "V2r_kms": 5., "phase_deg": 0., "c1_change_kms": -5.,
            "c3_max_abs_kms": float(np.max(np.abs(profile["c3_kms"]))),
            "max_error_against_minus5cos_theta_kms": float(np.max(np.abs(correction + 5 * np.cos(theta)))),
            "meaning": "Exactly the same LOS velocity as reducing the circular speed by5km/s. Any common linear beam operator preserves the degeneracy; this is not a fit or a derived physical gas response."}


def sensitivities(data, operator, solutions):
    return {"phase_resolution": phase_resolution(data, operator, solutions),
            "profile_flexibility": flexibility(data, operator[0]), "aligned_example": aligned_example(data, operator)}
