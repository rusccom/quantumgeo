"""Inclination-dependent, flux-preserving stellar and observed gas reconstructions."""
import numpy as np

from gqumond_disk_check.disk_model import component_potential
from gqumond_disk_check.inclination_profiles import direct_profile
from gqumond_disk_check.synthetic_reprojection import azimuth_grid, reprojected_component

KEYS = ("potential", "first", "second")


def molecular_surface(data, radius, ratio):
    angle, weight = azimuth_grid()
    factor = np.sqrt(np.cos(angle) ** 2 + ratio ** 2 * np.sin(angle) ** 2)
    r = np.asarray(radius)[:, None] * factor
    source = data["gas"]
    values = np.interp(r, source["radius_kpc"], source["h2_msun_pc2"], right=0)
    return ratio * (values @ weight)


def inclined_profiles(data, inclination):
    meta = data["metadata"]
    ratio = np.cos(np.deg2rad(inclination)) / np.cos(np.deg2rad(meta["inclination_deg"]))
    stars = reprojected_component(data["stars"], ratio)
    gas = direct_profile(meta["name"], inclination)
    hi = {"radius_kpc": gas["radius_kpc"], "surface": gas["hi_msun_pc2"]}
    molecule = molecular_surface(data, gas["radius_kpc"], ratio)
    total = hi | {"surface": hi["surface"] + molecule}
    return stars, total, hi


def direct_coefficients(data, inclination, grid, settings):
    profiles = inclined_profiles(data, inclination)
    heights = [data["star_height_kpc"], data["gas_height_kpc"], data["gas_height_kpc"]]
    factors = [1.0, settings.get("gas_tail_factor", 1.0), settings.get("gas_tail_factor", 1.0)]
    potentials, masses = [], []
    for profile, height, tail in zip(profiles, heights, factors):
        coefficient, mass = component_potential(profile | {"tail_factor": tail}, height, grid)
        potentials.append(np.array([coefficient[key] for key in KEYS]))
        masses.append(float(mass))
    return np.array(potentials), np.array(masses)
