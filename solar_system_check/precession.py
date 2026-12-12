"""First-order Gauss averaging; exact eccentricity and interpolation shape."""
import numpy as np
from scipy.integrate import quad

from force_laws import ANOMALIES


def mean_motion(planet):
    return np.sqrt(planet["gm"] / planet["a_m"] ** 3)


def gauss_shift(planet, model, scale):
    a, e, gm = planet["a_m"], planet["e"], planet["gm"]
    anomaly = ANOMALIES[model]
    reference = anomaly(gm / a ** 2, scale)

    def integrand(f):
        radius = a * (1 - e ** 2) / (1 + e * np.cos(f))
        extra = anomaly(gm / radius ** 2, scale) / reference
        return extra * (radius / a) ** 2 * np.cos(f) / e

    integral, error = quad(integrand, 0, 2 * np.pi, epsabs=1e-11, epsrel=1e-11)
    coefficient = reference * a ** 2 / gm
    return coefficient * integral, coefficient * error


def analytic_rate(planet, model, scale):
    a, e, gm = planet["a_m"], planet["e"], planet["gm"]
    n = mean_motion(planet)
    root = np.sqrt(1 - e ** 2)
    if model == "dt":
        return -scale * root / (n * a)
    return -scale ** 2 * a * (4 + e ** 2) * root / (4 * gm * n)


def rate_mas_cy(shift, planet, century_s):
    radians_per_second = shift * mean_motion(planet) / (2 * np.pi)
    return radians_per_second * century_s * (180 / np.pi) * 3600000


def prediction(planet, model, scale, century_s):
    shift, error = gauss_shift(planet, model, scale)
    approximate = analytic_rate(planet, model, scale)
    approximation = approximate * century_s * (180 / np.pi) * 3600000
    rate = rate_mas_cy(shift, planet, century_s)
    return {"planet": planet["name"], "model": model, "scale_m_s2": scale,
            "shift_rad_orbit": shift, "precession_mas_cy": rate,
            "analytic_mas_cy": approximation,
            "quadrature_error_mas_cy": abs(rate_mas_cy(error, planet, century_s)),
            "asymptotic_relative_difference": abs(rate / approximation - 1)}
