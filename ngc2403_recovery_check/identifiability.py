"""Exact inclination family, Jacobian rank and external-geometry requirements."""
import numpy as np

from ngc2403_noise_check import whiten
from ngc2403_recovery_check.forward import render
from ngc2403_recovery_check.injection import equivalent_inclination
from ngc2403_recovery_check.model import monopole_speed, physical_model, physical_to_observed, physical_vector


def observable_jacobian(values):
    steps = 1e-5 * np.maximum(1., np.abs(values))
    changes = np.diag(steps)
    return np.column_stack([(physical_to_observed(values + delta) - physical_to_observed(values - delta)) / (2 * step)
                            for delta, step in zip(changes, steps)])


def rank_report(jacobian, parameters, inclination):
    mapping = observable_jacobian(physical_vector(parameters, inclination))
    physical = jacobian @ mapping
    singular = np.linalg.svd(physical, compute_uv=False)
    prior_row = np.array([[0., 0., 0., 0., 0., 0., 1.]])
    return {"observable_parameters": 6, "observable_rank": int(np.linalg.matrix_rank(jacobian)),
            "physical_parameters_including_inclination": 7,
            "physical_rank": int(np.linalg.matrix_rank(physical)), "physical_singular_values": singular,
            "rank_with_independent_one_degree_inclination_constraint": int(np.linalg.matrix_rank(np.vstack((physical, prior_row)))),
            "meaning": "The extra rank comes from independent geometry information, not from more channels or lower noise."}


def profile_inclination(parameters, operator, noise, data):
    reference = render(parameters, operator)
    base_rss = float(np.sum(whiten(reference - data, noise)**2))
    rows = []
    for inclination in np.linspace(60., 72., 49):
        model = physical_model(parameters, inclination)
        prediction = render(physical_to_observed(physical_vector(parameters, inclination)), operator)
        rss = float(np.sum(whiten(prediction - data, noise)**2))
        rows.append({"inclination_deg": inclination, "intrinsic_axis_ratio": model["sy_kpc"] / model["sx_kpc"],
                     "monopole_speed_3kpc_kms": monopole_speed(parameters, inclination), "profile_rss_minus_minimum": rss - base_rss,
                     "max_spectral_difference_noise_units": float(np.max(np.abs(prediction - reference)))})
    return rows


def geometry_requirements(parameters, inclination):
    speed = monopole_speed(parameters, inclination)
    rows = []
    for tolerance in (1., 2., 5.):
        lower = equivalent_inclination(parameters, speed + tolerance)
        upper = equivalent_inclination(parameters, speed - tolerance)
        rows.append({"speed_tolerance_kms": tolerance, "allowed_inclination_deg": [lower, upper],
                     "offset_from_reference_deg": [lower - inclination, upper - inclination]})
    return {"conditional_geometry_ranges": rows,
            "interpretation": "Deterministic bounds inside this toy family with exact projected observables. These are not measured NGC2403 uncertainties or a universal observing requirement."}
