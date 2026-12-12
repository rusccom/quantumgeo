"""Standard nu_2 primitive with Q(0)=0; this constant matters in screened GQUMOND."""
import numpy as np

from qumond_efe_check.quadrupole import nu_minus_one


def primitive_excess(s):
    """Return Q(s^2)/s^2 - 1 without cancellation at high acceleration."""
    x = s * (1 + nu_minus_one(s))
    mu = x / np.hypot(x, 1)
    excess = np.arcsinh(x) - (x * x + mu) / ((1 + x * x) * (1 + mu))
    return excess / (s * s)


def response(s):
    s = np.asarray(s, dtype=float)
    nu_excess = nu_minus_one(s)
    x = s * (1 + nu_excess)
    small_x = np.minimum(x, 0.05)
    polynomial = 4 / 3 + small_x ** 2 * (-4 / 5 + small_x ** 2 * (9 / 14 + small_x ** 2 * (-5 / 9 + small_x ** 2 * 175 / 352)))
    series = small_x ** 3 * polynomial / (s * s) - 1
    r_excess = np.where(x < 0.05, series, primitive_excess(s))
    return nu_excess, r_excess, nu_excess - r_excess


def nu_log_derivative(s):
    nu = 1 + nu_minus_one(s)
    return -1 / (nu * s * np.hypot(s, 2))


def coefficients(v, cosine, field, length_ratio):
    w = v * v
    u = (w - field) ** 2 + 2 * w * field * (1 - cosine)
    added = 6 * length_ratio ** 2 * v ** 6
    total = u + added
    nu_excess, _, difference = response(np.sqrt(total))
    fraction = u / total
    return nu_excess - (added / total) * difference, fraction * difference
