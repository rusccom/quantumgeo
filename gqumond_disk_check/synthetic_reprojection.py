"""Flux-preserving inclination changes of a synthetic axisymmetric sky image.

This is a geometry assumption for one-dimensional stellar/CO profiles, not a
reduction of observed two-dimensional stellar or CO images. The source profile
uses the same positive log spline and exponential tail as the disk solver.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from gqumond_disk_check.density_profile import profile_mass, radial_profile, surface_density


@lru_cache(maxsize=4)
def azimuth_grid(order=128):
    nodes, weights = leggauss(order)
    angle = np.pi / 4 * (nodes + 1)
    return angle, weights / 2


def reprojected_surface(radius, profile, cosine_ratio, order=128):
    angle, weights = azimuth_grid(order)
    factor = np.sqrt(np.cos(angle)**2 + cosine_ratio**2 * np.sin(angle)**2)
    values = surface_density(np.asarray(radius)[:, None] * factor, profile)
    return cosine_ratio * (values @ weights)


def sampling_radii(component, cosine_ratio):
    original = np.asarray(component["radius_kpc"])
    extent = original[-1] / min(cosine_ratio, 1)
    dense = np.geomspace(max(1e-5, original[0]), extent, max(401, 4 * len(original)))
    return np.unique(np.r_[0., original, dense])


def reprojected_component(component, cosine_ratio, radius=None):
    if cosine_ratio <= 0:
        raise ValueError("The inclination cosine ratio must be positive")
    if np.isclose(cosine_ratio, 1, rtol=0, atol=1e-14) and radius is None:
        return {"radius_kpc": np.asarray(component["radius_kpc"]).copy(),
                "surface": np.asarray(component["surface"]).copy()}
    radius = sampling_radii(component, cosine_ratio) if radius is None else np.asarray(radius)
    if not np.any(np.asarray(component["surface"]) > 0):
        return {"radius_kpc": radius, "surface": np.zeros_like(radius)}
    source = radial_profile(component["radius_kpc"], component["surface"])
    values = reprojected_surface(radius, source, cosine_ratio)
    sampled = radial_profile(radius, values)
    normalization = profile_mass(source) / profile_mass(sampled)
    return {"radius_kpc": radius, "surface": values * normalization,
            "mass_normalization": float(normalization)}


def reprojection_check(component, cosine_ratio):
    source = radial_profile(component["radius_kpc"], component["surface"])
    result = reprojected_component(component, cosine_ratio)
    final = radial_profile(result["radius_kpc"], result["surface"])
    radius = result["radius_kpc"]
    lower = reprojected_surface(radius, source, cosine_ratio, 64)
    upper = reprojected_surface(radius, source, cosine_ratio, 128)
    significant = upper > np.max(upper) * 1e-6
    return {"cosine_ratio": float(cosine_ratio),
            "mass_ratio": float(profile_mass(final) / profile_mass(source)),
            "sampling_mass_normalization": result.get("mass_normalization", 1.0),
            "angular_max_relative_difference": float(np.max(np.abs(lower[significant] / upper[significant] - 1))),
            "scope": "Synthetic axisymmetric image; measured stellar ellipticity and warps unavailable"}
