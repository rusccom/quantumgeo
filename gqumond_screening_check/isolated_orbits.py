"""Additional radial screening check; the external-field quadrupole is calculated separately."""
import numpy as np
from scipy.integrate import quad

from galaxy_response import point_mass_excess
from solar_system_check.inputs import load_orbits


def excess_at_radius(radius, ell, parameters):
    y = parameters["solar_gm_m3_s2"] / (radius * radius * parameters["a0_m_s2"])
    return float(point_mass_excess(y, (ell / radius) ** 2))


def perihelion_shift(planet, ell, parameters):
    a, e = planet["a_m"], planet["e"]
    reference = excess_at_radius(a, ell, parameters)
    def integrand(anomaly):
        radius = a * (1 - e * e) / (1 + e * np.cos(anomaly))
        return excess_at_radius(radius, ell, parameters) / reference * np.cos(anomaly) / e
    integral = quad(integrand, 0, 2 * np.pi, epsabs=1e-10, epsrel=1e-10)[0]
    return reference * integral


def radial_orbits(ell_pc, parameters):
    orbits = load_orbits()
    ell = ell_pc * parameters["parsec_m"]
    rows = []
    for planet in orbits["planets"]:
        shift = perihelion_shift(planet, ell, parameters)
        n = np.sqrt(planet["gm"] / planet["a_m"] ** 3)
        rate = shift * n / (2 * np.pi) * orbits["century_s"] * 180 / np.pi * 3600000
        rows.append({"planet": planet["name"], "ell_pc": ell_pc,
                     "fractional_radial_force_at_a": excess_at_radius(planet["a_m"], ell, parameters),
                     "additional_precession_mas_cy": float(rate)})
    return rows
