"""Spherical limits of the fixed GQUMOND action; these are not disk fits."""
import numpy as np

from gqumond_screening_check.response import nu_log_derivative, response


def point_mass_excess(y, t):
    """Stable g/gN-1, y=gN/a0 and t=(ell/r)^2, including Hessian terms."""
    y, t = np.asarray(y, dtype=float), np.asarray(t, dtype=float)
    h = 1 + 6 * t
    s = y * np.sqrt(h)
    _, r_minus_one, c = response(s)
    correction = (1 + 14 * t + 96 * t * t) * c
    correction -= 4 * t * (1 + 9 * t) * nu_log_derivative(s)
    return r_minus_one + correction / (h * h)


def point_mass_boost(y, t):
    """Return the full acceleration ratio g/gN."""
    return 1 + point_mass_excess(y, t)


def deep_asymptote(radius_over_ell):
    """Exact deep-MOND point-mass ratio g_screen/g_QUMOND."""
    t = np.asarray(radius_over_ell, dtype=float) ** -2
    return (3 + 40 * t + 102 * t * t) / (3 * (1 + 6 * t) ** 2.25)


def radial_invariants(jet, radius, ell):
    g, gp, gpp = jet
    d = g * g + ell * ell * (gp * gp + 2 * g * g / radius ** 2)
    dp = 2 * g * gp + ell * ell * (
        2 * gp * gpp + 4 * g * gp / radius ** 2 - 4 * g * g / radius ** 3)
    laplacian_gradient = gpp + 2 * gp / radius - 2 * g / radius ** 2
    return d, dp, laplacian_gradient


def spherical_boost(jet, radius, ell, a0):
    """Use consistent radius units in ell, gN derivatives and radius; r>0."""
    g, gp, _ = jet
    d, dp, laplacian_gradient = radial_invariants(jet, radius, ell)
    s = np.sqrt(d) / a0
    _, r_minus_one, c = response(s)
    f = g * g * c / d
    fp = 2 * g * gp * c / d
    fp += g * g * (nu_log_derivative(s) / 2 - 2 * c) * dp / (d * d)
    hessian = ell * ell * (gp * fp + f * laplacian_gradient) / g
    return 1 + r_minus_one + f - hessian


def plummer_jet(radius, scale, amplitude):
    """gN and first two radius derivatives; amplitude=GM in radius units."""
    d = radius * radius + scale * scale
    g = amplitude * radius / d ** 1.5
    gp = amplitude * (scale * scale - 2 * radius * radius) / d ** 2.5
    gpp = 3 * amplitude * radius * (2 * radius * radius - 3 * scale * scale) / d ** 3.5
    return g, gp, gpp


def plummer_row(model, radius_ratio, ell, parameters):
    mass, scale = model
    radius = scale * radius_ratio
    amplitude = mass * parameters["solar_gm_m3_s2"] / parameters["parsec_m"] ** 2
    jet = plummer_jet(radius, scale, amplitude)
    a0 = parameters["a0_m_s2"]
    baseline = 1 + response(jet[0] / a0)[0]
    screened = spherical_boost(jet, radius, ell, a0)
    return {"model": "isolated_spherical_plummer", "mass_solar": mass,
            "scale_pc": scale, "radius_pc": radius, "ell_pc": float(ell),
            "gN_m_s2": float(jet[0]), "g_screen_m_s2": float(jet[0] * screened),
            "g_qumond_m_s2": float(jet[0] * baseline),
            "fractional_change": float(screened / baseline - 1)}


def galaxy_diagnostics(ell_pc, parameters):
    """Necessary spherical checks; no SPARC disk geometry or data likelihood."""
    models = [(1e8, 300.0), (1e10, 3000.0), (1e11, 5000.0)]
    radii = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
    return [plummer_row(model, radius, ell_pc, parameters)
            for model in models for radius in radii]
