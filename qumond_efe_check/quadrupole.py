"""Full-T (standard nu_2) QUMOND quadrupole; Desmond et al. 2024, Eq. 10-12."""
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre


def nu_minus_one(s):
    root = np.hypot(s, 2.0)
    nu = np.sqrt((s + root) / (2 * s))
    return 2 / (s * (root + s) * (nu + 1))


def newtonian_external(eta, vertical=0.0):
    """eta is physical g_ext/a0; vertical is 2*pi*G*Sigma_b/a0."""
    if vertical == 0:
        return eta * eta / np.hypot(eta, 1.0)
    def residual(e_newton):
        argument = np.hypot(e_newton, vertical)
        return e_newton * (1 + nu_minus_one(argument)) - eta
    return brentq(residual, 0, eta, xtol=1e-14, rtol=1e-13)


@lru_cache(maxsize=16)
def angular_rule(order):
    return roots_legendre(order)


def angular_integral(v, e_newton, rule):
    """xi -> s -> u=sqrt(s) removes the integrable force-zero singularity."""
    nodes, weights = rule
    v2 = v * v
    low = abs(e_newton - v2)
    u_low, u_high = np.sqrt(low), np.sqrt(e_newton + v2)
    half_width = (u_high - u_low) / 2
    u = (u_low + u_high) / 2 + half_width * nodes
    s = u * u
    xi = -1 + (s - low) * (s + low) / (2 * e_newton * v2)
    jacobian = 2 * u ** 3 / (e_newton * v2)
    kernel = e_newton * (3 * xi - 5 * xi ** 3) + v2 * (1 - 3 * xi ** 2)
    baseline = nu_minus_one(np.hypot(e_newton, v2))
    difference = nu_minus_one(s) - baseline
    return float(1.5 * half_width * np.dot(weights, difference * kernel * jacobian))


def q_coefficient(e_newton, order=32, cutoff=100.0):
    if e_newton <= 0 or order < 8 or cutoff <= 2 * np.sqrt(e_newton):
        raise ValueError("Require eN>0, order>=8 and cutoff>2*sqrt(eN)")
    saddle = np.sqrt(e_newton)
    splits = [0, saddle / 4, saddle, 2 * saddle, 4 * saddle, 10 * saddle]
    splits = sorted(set(value for value in splits if value < cutoff)) + [cutoff]
    rule = angular_rule(order)
    parts = [quad(angular_integral, left, right, args=(e_newton, rule),
                  epsabs=2e-12, epsrel=2e-11, limit=150)
             for left, right in zip(splits[:-1], splits[1:])]
    return sum(value for value, _ in parts), sum(error for _, error in parts)


def prediction(a0, g_external, solar_gm, options=None):
    options = options or {}
    eta = g_external / a0
    vertical = options.get("vertical_newtonian_m_s2", 0.0) / a0
    e_newton = float(newtonian_external(eta, vertical))
    order, cutoff = options.get("order", 32), options.get("cutoff", 100.0)
    q, error = q_coefficient(e_newton, order, cutoff)
    factor = float(-3 * a0 ** 1.5 / (2 * np.sqrt(solar_gm)))
    return {"a0_m_s2": a0, "g_external_m_s2": g_external, "eta_physical": eta,
            "eN": e_newton, "q": q, "Q2_s2": factor * q,
            "outer_quad_error_estimate_s2": abs(factor) * error,
            "angular_order": order, "v_cutoff": cutoff,
            "vertical_newtonian_m_s2": vertical * a0}
