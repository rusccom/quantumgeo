"""Linear interpolation of Newtonian potentials, preceding the nonlinear action."""
import numpy as np

from gqumond_disk_check.multipoles import angular_grid, potential_jet
from gqumond_disk_check.nuisance_baryons import KEYS, direct_coefficients

def default_angles(data):
    center = data["metadata"]["inclination_deg"]
    offsets = np.array([-24, -18, -12, -9, -6, -3, 0, 3, 6, 9, 12, 18, 24])
    return np.unique(np.clip(center + offsets, 15, 87.0))


def make_grid(settings):
    radius = np.geomspace(settings["r_min"], settings["r_max"], settings["radial_count"])
    angular = angular_grid(settings["max_degree"], settings["angular_count"])
    return radius, angular


def build_bank(data, settings, angles=None):
    grid = make_grid(settings)
    angles = default_angles(data) if angles is None else np.asarray(angles)
    arrays, masses = [], []
    for inclination in angles:
        coefficients, mass = direct_coefficients(data, inclination, grid, settings)
        arrays.append(coefficients)
        masses.append(mass)
    return {"data": data, "settings": settings, "radius": grid[0], "angular": grid[1],
            "angles": angles, "coefficients": np.array(arrays), "masses": np.array(masses)}


def interpolated_coefficients(bank, inclination):
    angles = bank["angles"]
    if not angles[0] <= inclination <= angles[-1]:
        raise ValueError("Inclination lies outside the computed potential bank")
    index = np.clip(np.searchsorted(angles, inclination) - 1, 0, len(angles) - 2)
    fraction = (inclination - angles[index]) / (angles[index + 1] - angles[index])
    return (1 - fraction) * bank["coefficients"][index] + fraction * bank["coefficients"][index + 1]


def combined_potential(bank, values, direct=False):
    inclination, ml, hi, molecule = values
    if direct:
        coefficients, _ = direct_coefficients(bank["data"], inclination,
                                               (bank["radius"], bank["angular"]), bank["settings"])
    else:
        coefficients = interpolated_coefficients(bank, inclination)
    combined = np.einsum("c,cdrl->drl", [ml, molecule, hi - molecule], coefficients)
    return dict(zip(KEYS, combined))


def evaluated_jet(bank, values, direct=False):
    potential = combined_potential(bank, values, direct)
    return potential_jet(bank["radius"], potential, bank["angular"])
