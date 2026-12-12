"""Exact weak quadrupole integral for the specified higher-spatial-derivative action."""
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from gqumond_screening_check.response import coefficients


@lru_cache(maxsize=12)
def rule(order):
    return roots_legendre(order)


def angular_kernel(v, field, length_ratio, order):
    cosine, weights = rule(order)
    alpha, beta = coefficients(v, cosine, field, length_ratio)
    alpha0, beta0 = coefficients(v, 0.0, field, length_ratio)
    polynomial = v * v * (3 - 9 * cosine ** 2) + field * (15 * cosine ** 3 - 9 * cosine)
    first = (alpha - alpha0) * polynomial
    second = -36 * length_ratio ** 2 * (beta - beta0) * v ** 4 * (3 * cosine ** 2 - 1)
    return float(np.dot(weights, first + second))


def dimensionless_integral(field, length_ratio, settings=None):
    settings = settings or {}
    order, cutoff = settings.get("order", 192), settings.get("v_max", 100.0)
    saddle = np.sqrt(field)
    scale = min(saddle, (field / max(length_ratio, 1e-20)) ** (1 / 3))
    points = [0, scale / 10, scale, saddle / 2, saddle, 2 * saddle, 10 * saddle, cutoff]
    points = sorted(set(value for value in points if value <= cutoff))
    args = (field, length_ratio, order)
    parts = [quad(angular_kernel, low, high, args=args, epsabs=1e-10,
                  epsrel=2e-9, limit=150) for low, high in zip(points[:-1], points[1:])]
    return sum(value for value, _ in parts), sum(error for _, error in parts)


def prediction(length_pc, parameters, settings=None):
    radius = parameters["r_mond_m"]
    ratio = length_pc * parameters["parsec_m"] / radius
    integral, error = dimensionless_integral(parameters["eN"], ratio, settings)
    factor = -3 * parameters["a0_m_s2"] / (4 * radius)
    return {"ell_pc": length_pc, "ell_over_r_mond": ratio,
            "Q2_s2": factor * integral, "dimensionless_integral": integral,
            "outer_quad_error_estimate_s2": abs(factor) * error,
            "angular_order": (settings or {}).get("order", 192),
            "v_max": (settings or {}).get("v_max", 100.0)}
