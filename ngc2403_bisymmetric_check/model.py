"""Smooth bounded bisymmetric profiles and their projected linear design."""
import numpy as np
from scipy.interpolate import BSpline


def knot_vector(radius, count=6):
    low, high = float(np.min(radius)), float(np.max(radius))
    interior = np.linspace(low, high, count - 2)[1:-1]
    return np.r_[np.repeat(low, 4), interior, np.repeat(high, 4)]


def radial_basis(radius, knots):
    count = len(knots) - 4
    clipped = np.clip(radius, knots[3], knots[-4])
    return BSpline(knots, np.eye(count), 3, extrapolate=False)(clipped)


def circular_speed(radius, context):
    curve = context["theory"]
    return np.interp(radius, curve["radius"], curve["amplitude"]) / context["sin_i"]


def nodes(context):
    return {"radius": context["radius"][:, None], "theta": context["theta"][:, None],
            "weight": np.ones((len(context["radius"]), 1))}


def circular_design(spatial, knots, sine):
    basis = radial_basis(spatial["radius"], knots)
    factor = spatial["weight"] * np.cos(spatial["theta"]) * sine
    return np.einsum("ij,ijk->ik", factor, basis)


def flow_design(spatial, knots, sine, phase):
    theta = spatial["theta"]
    angle = 2 * (theta - np.deg2rad(phase))
    basis = radial_basis(spatial["radius"], knots)
    tangential = -sine * np.cos(angle) * np.cos(theta)
    radial = -sine * np.sin(angle) * np.sin(theta)
    columns = [np.einsum("ij,ijk->ik", spatial["weight"] * factor, basis)
               for factor in (tangential, radial)]
    return np.column_stack(columns)


def baseline_velocity(spatial, context):
    disk = circular_speed(spatial["radius"], context) * np.cos(spatial["theta"])
    return context["theory"]["systemic_kms"] + context["sin_i"] * np.sum(spatial["weight"] * disk, axis=1)


def perturbation(radius, theta, solution):
    basis = radial_basis(np.asarray(radius), np.asarray(solution["radial_knots"]))
    coefficients = np.asarray(solution["coefficients_kms"]).reshape(2, -1)
    tangential, radial = (basis @ values for values in coefficients)
    angle = 2 * (np.asarray(theta) - np.deg2rad(solution["phase_deg"]))
    return -tangential * np.cos(angle) * np.cos(theta) - radial * np.sin(angle) * np.sin(theta)


def harmonic_profiles(radius, solution, context):
    basis = radial_basis(radius, np.asarray(solution["radial_knots"]))
    tangential, radial = (basis @ values for values in np.asarray(solution["coefficients_kms"]).reshape(2, -1))
    cosine, sine = np.cos(2 * np.deg2rad(solution["phase_deg"])), np.sin(2 * np.deg2rad(solution["phase_deg"]))
    first, third = -.5 * (tangential + radial), -.5 * (tangential - radial)
    circular = circular_speed(radius, context)
    return {"radius_nominal_kpc": radius, "Vt_fixed_kms": circular, "V2t_kms": tangential,
            "V2r_kms": radial, "c1_kms": circular + first * cosine, "s1_kms": first * sine,
            "c3_kms": third * cosine, "s3_kms": third * sine}
