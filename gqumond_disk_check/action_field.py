"""Exact GQUMOND difference, including the weak Green kernel's local tensor term."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre

from gqumond_disk_check.multipoles import radial_integrals
from gqumond_screening_check.response import response


def invariants(jet):
    u = jet["p_r"] ** 2 + jet["p_theta"] ** 2
    w = sum(jet[key] ** 2 for key in ("H_rr", "H_thetatheta", "H_phiphi"))
    return u, w + 2 * jet["H_rtheta"] ** 2


def action_coefficients(jet, a0, ell):
    u, w = invariants(jet)
    epsilon = ell ** 2 * w / u
    y, s = np.sqrt(u) / a0, np.sqrt(u + ell ** 2 * w) / a0
    nu_y, nu_s = 1 + response(y)[0], 1 + response(s)[0]
    c = response(s)[2]
    difference = -2 * epsilon / (y * y * (1 + epsilon))
    difference /= (np.hypot(1, 2 / s) + np.hypot(1, 2 / y)) * (nu_s + nu_y)
    return nu_y, difference - epsilon / (1 + epsilon) * c, c / (1 + epsilon)


def angular_moment(values, polynomial, angular):
    return 2 * values @ (polynomial * angular["weight"]).T


def flux_moments(jet, coefficients, angular):
    alpha, tensor = coefficients
    moment = lambda values, p: angular_moment(values, p, angular)
    p, pt = angular["P"], angular["Pt"]
    vector = {"A0": moment(alpha * jet["p_r"], p), "A1": moment(alpha * jet["p_theta"], pt)}
    if np.ndim(tensor) == 0 and tensor == 0:
        return vector | {key: np.zeros_like(vector["A0"]) for key in ("T0", "T1", "T2", "T3")}
    return vector | {
            "T0": moment(tensor * jet["H_rr"], p),
            "T1": moment(tensor * jet["H_rtheta"], pt),
            "T2": moment(tensor * (jet["H_thetatheta"] + jet["H_phiphi"]), p),
            "T3": moment(tensor * jet["H_thetatheta"], angular["Ptt"])
            + moment(tensor * jet["H_phiphi"], angular["cotPt"])}


def radial_source(radius, moments, power):
    a0, a1, t0, t1, t2, t3 = [moments[key] for key in ("A0", "A1", "T0", "T1", "T2", "T3")]
    return (radius[:, None] * (power * a0 + a1) + power * (power - 1) * t0
            + 2 * (power - 1) * t1 + power * t2 + t3)


def weak_force(radius, moments, angular):
    degree = angular["degree"]
    inside = radial_source(radius, moments, degree)
    outside = radial_source(radius, moments, -degree - 1)
    inner, outer = radial_integrals(radius, inside, outside, degree)
    derivative = CubicSpline(np.log(radius), moments["T0"], axis=0)(np.log(radius), 1)
    force = -(degree + 1) * inner + degree * outer + inside - outside
    force -= (2 * degree + 1) * derivative
    center = np.array([eval_legendre(int(l), 0) for l in degree])
    return (force @ center) / (2 * radius)


def disk_forces(radius, jet, angular, parameters):
    nu, delta_alpha, beta = action_coefficients(jet, parameters["a0"], parameters["ell"])
    baseline = flux_moments(jet, (nu, 0.0), angular)
    delta = flux_moments(jet, (delta_alpha, parameters["ell"] ** 2 * beta), angular)
    return {"qumond": weak_force(radius, baseline, angular),
            "delta": weak_force(radius, delta, angular)}


def qumond_force(radius, jet, angular, a0):
    nu = 1 + response(np.hypot(jet["p_r"], jet["p_theta"]) / a0)[0]
    return weak_force(radius, flux_moments(jet, (nu, 0.0), angular), angular)
