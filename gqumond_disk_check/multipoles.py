"""Axisymmetric Poisson integrals, with exact integration of cubic log-radius cells."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre, hyp1f1, roots_legendre


def angular_grid(max_degree, count):
    cosine, weight = roots_legendre(2 * count)
    cosine, weight = cosine[count:], weight[count:]
    degree = np.arange(0, max_degree + 1, 2)
    polynomial = np.array([eval_legendre(int(l), cosine) for l in degree])
    previous = np.array([eval_legendre(max(int(l) - 1, 0), cosine) for l in degree])
    first = degree[:, None] * (previous - cosine * polynomial) / (1 - cosine ** 2)
    second = (2 * cosine * first - degree[:, None] * (degree[:, None] + 1) * polynomial) / (1 - cosine ** 2)
    return {"cosine": cosine, "weight": weight, "degree": degree,
            "P": polynomial, "Pt": -np.sqrt(1 - cosine ** 2) * first,
            "Ptt": (1 - cosine ** 2) * second - cosine * first,
            "cotPt": -cosine * first}


def exponential_weights(rate, step):
    j = [step * hyp1f1(1, k + 2, -rate * step) / (k + 1) for k in range(4)]
    return (2 * j[3] - 3 * j[2] + j[0], -2 * j[3] + 3 * j[2],
            step * (j[3] - 2 * j[2] + j[1]), step * (j[3] - j[2]))


@lru_cache(maxsize=8)
def _cached_cell_weights(radius_bytes, rate_bytes, rate_shape, dimensions):
    logarithm = np.frombuffer(radius_bytes, dtype=np.float64)
    rates = np.frombuffer(rate_bytes, dtype=np.float64).reshape(rate_shape)
    step = np.diff(logarithm).reshape((-1,) + (1,) * (dimensions - 1))
    arrays = (*exponential_weights(rates, step), np.exp(-rates * step))
    for array in arrays:
        array.setflags(write=False)
    return arrays


def cell_weights(log_radius, rates, dimensions):
    logarithm = np.asarray(log_radius, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    return _cached_cell_weights(logarithm.tobytes(), rates.tobytes(), rates.shape, dimensions)


def causal_integral(log_radius, values, rates, initial=None):
    values = np.asarray(values, dtype=np.result_type(values, np.float64))
    derivative = CubicSpline(log_radius, values, axis=0)(log_radius, 1)
    w0, w1, d0, d1, decay = cell_weights(log_radius, rates, values.ndim)
    forcing = w0 * values[:-1] + w1 * values[1:]
    forcing += d0 * derivative[:-1] + d1 * derivative[1:]
    result = np.zeros_like(values)
    result[0] = 0 if initial is None else initial
    for index in range(1, len(values)):
        result[index] = decay[index - 1] * result[index - 1] + forcing[index - 1]
    return result


def radial_integrals(radius, inner_source, outer_source, degree):
    logarithm = np.log(radius)
    inner = causal_integral(logarithm, inner_source, degree + 1)
    outer = causal_integral(-logarithm[::-1], outer_source[::-1], degree)[::-1]
    return inner, outer


def project(values, angular):
    return values @ (angular["P"] * angular["weight"]).T * (2 * angular["degree"] + 1)


def poisson(radius, source, angular):
    degree = angular["degree"]
    moment = project(source, angular)
    inner, outer = radial_integrals(radius, moment * radius[:, None] ** 2,
                                   moment * radius[:, None] ** 2, degree)
    potential = -(inner + outer) / (2 * degree + 1)
    first = ((degree + 1) * inner - degree * outer) / (2 * degree + 1) / radius[:, None]
    second = moment - 2 * first / radius[:, None]
    second += degree * (degree + 1) * potential / radius[:, None] ** 2
    return {"potential": potential, "first": first, "second": second}


def potential_jet(radius, coefficients, angular):
    r = radius[:, None]
    phi, first, second = [coefficients[key] for key in ("potential", "first", "second")]
    pr, pt = first @ angular["P"], phi @ angular["Pt"] / r
    hrt = (first - phi / r) @ angular["Pt"] / r
    htt = pr / r + phi @ angular["Ptt"] / r ** 2
    hpp = pr / r + phi @ angular["cotPt"] / r ** 2
    return {"p_r": pr, "p_theta": pt, "H_rr": second @ angular["P"],
            "H_rtheta": hrt, "H_thetatheta": htt, "H_phiphi": hpp}


def midplane_force(radius, coefficients, angular):
    central = np.array([eval_legendre(int(l), 0) for l in angular["degree"]])
    return coefficients["first"] @ central
