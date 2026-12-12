"""Physical phantom-density shells of the full-T QUMOND solar quadrupole."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from qumond_efe_check.quadrupole import angular_rule, nu_minus_one


def nu_derivative(s):
    nu = 1 + nu_minus_one(s)
    return -1 / (nu * s * s * np.hypot(s, 2.0))


def field_angle_rule(w, external, order):
    nodes, weights = angular_rule(order)
    low = abs(external - w)
    first, last = np.sqrt(low), np.sqrt(external + w)
    half = (last - first) / 2
    u = (first + last) / 2 + half * nodes
    s = u * u
    cosine = 1 - (s - low) * (s + low) / (2 * external * w)
    jacobian = 2 * u ** 3 / (external * w)
    return s, cosine, half * weights * jacobian


def density_angular_integral(w, external, order):
    s, cosine, weights = field_angle_rule(w, external, order)
    parallel = ((w - external) * (w + external) + s * s) / (2 * w)
    kernel = (s * s - 3 * parallel * parallel) * (3 * cosine ** 2 - 1) / 2
    return float(np.dot(weights, nu_derivative(s) / s * kernel))


def boundary_coefficient(log_radius, external, order=64):
    """Physical finite-shell Q2 = compact-integral Q2 + [B(r)]outer-inner."""
    radius = np.exp(log_radius)
    w = radius ** -2
    s, cosine, weights = field_angle_rule(w, external, order)
    kernel = (w - external * cosine) * (3 * cosine ** 2 - 1) / 2
    return float(1.5 / radius * np.dot(weights, nu_minus_one(s) * kernel))


def dimensionless_shell(log_radius, external, order=64):
    """dQ2/dln(r), in units a0/rM; r is supplied as ln(r/rM)."""
    radius = np.exp(log_radius)
    if radius < 0.01:
        return 22 * external ** 2 * radius ** 5 / 5
    if radius > 100:
        return -6 * external * nu_derivative(external) / (5 * radius ** 3)
    w = radius ** -2
    return 1.5 * radius ** -3 * density_angular_integral(w, external, order)


def integrate_shell(bounds, external, order=64, sign=0):
    left, right = bounds
    if right - left < 1e-13:
        return 0.0
    saddle = -np.log(external) / 2
    splits = [left] + [point for point in (-np.log(100), saddle, np.log(100))
                       if left + 1e-12 < point < right - 1e-12] + [right]
    def integrand(value):
        shell = dimensionless_shell(value, external, order)
        return shell if sign == 0 else max(sign * shell, 0)
    parts = [quad(integrand, a, b, epsabs=2e-11, epsrel=2e-9, limit=200)[0]
             for a, b in zip(splits[:-1], splits[1:])]
    return float(sum(parts))


def shell_parameters(parameters):
    a0 = parameters["a0_m_s2"]
    radius_m = np.sqrt(parameters["solar_gm_m3_s2"] / a0)
    return {"external": parameters["eN"], "order": parameters.get("order", 64),
            "radius_au": radius_m / parameters.get("au_m", 149597870700.0),
            "factor": a0 / radius_m,
            "bounds": np.log(parameters.get("radius_limits_rM", [1e-4, 1e4]))}


def profile_grid(options, count):
    left, right = options["bounds"]
    saddle = -np.log(options["external"]) / 2
    regular = np.linspace(left, right, count)
    local = saddle + np.linspace(-0.1, 0.1, 61)
    points = np.concatenate((regular, local, [saddle]))
    return np.unique(points[(points >= left) & (points <= right)])


def profile_rows(options, grid):
    external, order = options["external"], options["order"]
    factor, radius_au = options["factor"], options["radius_au"]
    cumulative, rows = 0.0, []
    previous = grid[0]
    for point in grid:
        cumulative += integrate_shell((previous, point), external, order)
        rows.append({"radius_au": float(radius_au * np.exp(point)),
                     "dQ2_dlnr_s2": factor * dimensionless_shell(point, external, order),
                     "Q2_inside_radius_s2": factor * cumulative})
        previous = point
    return rows


def radial_quantiles(options, positive):
    left, right = options["bounds"]
    external, order = options["external"], options["order"]
    values = {}
    for fraction in (0.1, 0.5, 0.9):
        def residual(point):
            return integrate_shell((left, point), external, order, 1) / positive - fraction
        point = brentq(residual, left, right, xtol=1e-8)
        values[f"positive_weight_r{int(fraction * 100)}_au"] = float(options["radius_au"] * np.exp(point))
    return values


def profile_summary(options):
    external, order = options["external"], options["order"]
    positive = integrate_shell(options["bounds"], external, order, 1)
    negative = integrate_shell(options["bounds"], external, order, -1)
    total, factor = positive - negative, options["factor"]
    summary = {"Q2_s2": factor * total, "positive_Q2_s2": factor * positive,
               "negative_Q2_s2": -factor * negative,
               "positive_to_net_ratio": positive / total,
               "negative_to_net_ratio": -negative / total,
               "rM_au": options["radius_au"],
               "newtonian_saddle_au": options["radius_au"] / np.sqrt(external),
               "quadrature_order": order, "radius_limits_rM": np.exp(options["bounds"]).tolist(),
               "inner_asymptotic_below_rM": 0.01, "outer_asymptotic_above_rM": 100,
               "quantile_definition": "Fractions of positive physical shell weight; not of signed net Q2."}
    summary.update(radial_quantiles(options, positive))
    return summary


def radial_regions(options, grid):
    external, order = options["external"], options["order"]
    shells = [dimensionless_shell(point, external, order) for point in grid]
    brackets = [(a, b) for a, b, fa, fb in zip(grid[:-1], grid[1:], shells[:-1], shells[1:])
                if fa * fb < 0]
    roots = [brentq(dimensionless_shell, a, b, args=(external, order)) for a, b in brackets]
    crossings = [float(options["radius_au"] * np.exp(point)) for point in roots]
    inside = {f"Q2_inside_{radius}_au_s2": options["factor"] * integrate_shell(
              (options["bounds"][0], np.log(radius / options["radius_au"])), external, order)
              for radius in (100, 1000, 3000, 10000, 30000, 100000)}
    return {"shell_sign_changes_au": crossings, **inside}


def radial_profile(parameters):
    options = shell_parameters(parameters)
    grid = profile_grid(options, parameters.get("radial_count", 401))
    summary = {**profile_summary(options), **radial_regions(options, grid)}
    return {"rows": profile_rows(options, grid), "summary": summary}
