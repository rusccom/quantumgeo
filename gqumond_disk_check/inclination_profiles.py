"""THINGS H I annuli at variable inclination; fixed center, PA and distance.

The cache contains immutable sky offsets and line-of-sight column densities.
No source map or saved nominal gas table is modified. Molecular gas is separate.
"""
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
from gqumond_disk_check.data_loader import metadata
from gqumond_disk_check.density_profile import radial_profile, surface_density
from gqumond_disk_check.map_profiles import annuli, image_data, tangent_offsets


def immutable(values):
    values.setflags(write=False)
    return values


@lru_cache(maxsize=3)
def map_cache(name):
    meta = metadata(name)
    values, header, beam = image_data(name)
    east, north = tangent_offsets(header, values.shape, meta)
    pa = np.deg2rad(meta["pa_deg"])
    conversion = 1.222e6 / ((header["RESTFREQ"] / 1e9)**2 * np.prod(beam))
    scale = meta["distance_mpc"] * 1000
    return {"major_kpc": immutable((east * np.sin(pa) + north * np.cos(pa)) * scale),
            "minor_kpc": immutable((east * np.cos(pa) - north * np.sin(pa)) * scale),
            "sigma_los": immutable(values * conversion * 0.020 / 1000),
            "width_kpc": max(0.15, 20 / 206265 * scale), "metadata": meta}


def direct_profile(name, inclination_deg):
    if not 0 < inclination_deg < 89:
        raise ValueError("Inclination must lie strictly between 0 and 89 degrees")
    source = map_cache(name)
    cosine = np.cos(np.deg2rad(inclination_deg))
    radius = np.hypot(source["major_kpc"], source["minor_kpc"] / cosine)
    r, hi, scatter, fraction = annuli(radius, source["sigma_los"] * cosine, source["width_kpc"])
    positive = np.flatnonzero(hi > 0.05)
    if not len(positive):
        raise ValueError("No H I annulus exceeds the adopted outer-profile threshold")
    last = min(len(r), positive[-1] + 4)
    return {"radius_kpc": r[:last], "hi_msun_pc2": np.maximum(hi[:last], 0),
            "azimuth_rms_msun_pc2": scatter[:last], "signal_fraction": fraction[:last],
            "width_kpc": source["width_kpc"], "inclination_deg": float(inclination_deg),
            "metadata": source["metadata"] | {"inclination_deg": float(inclination_deg)}}


def sampled_hi(profile, radius):
    smooth = radial_profile(profile["radius_kpc"], profile["hi_msun_pc2"])
    return surface_density(radius, smooth)


def profile_bank(name, offsets=None):
    offsets = np.arange(-9, 9.01, 1.5) if offsets is None else np.asarray(offsets)
    inclinations = metadata(name)["inclination_deg"] + offsets
    profiles = [direct_profile(name, angle) for angle in inclinations]
    width = profiles[0]["width_kpc"]
    outer = max(profile["radius_kpc"][-1] for profile in profiles)
    radius = np.arange(width / 2, outer + width / 4, width)
    values = np.array([sampled_hi(profile, radius) for profile in profiles])
    spline = CubicSpline(inclinations, np.log(values), axis=0, extrapolate=False)
    return {"name": name, "inclinations_deg": inclinations, "radius_kpc": radius,
            "profiles": profiles, "log_hi_spline": spline, "width_kpc": width}


def interpolated_profile(bank, inclination_deg):
    if not bank["inclinations_deg"][0] <= inclination_deg <= bank["inclinations_deg"][-1]:
        raise ValueError("Inclination is outside the interpolation bank")
    return {"radius_kpc": bank["radius_kpc"].copy(),
            "hi_msun_pc2": np.exp(bank["log_hi_spline"](inclination_deg)),
            "width_kpc": bank["width_kpc"], "inclination_deg": float(inclination_deg)}


def midpoint_check(bank, offset=2.25):
    angle = metadata(bank["name"])["inclination_deg"] + offset
    exact = direct_profile(bank["name"], angle)
    radius = bank["radius_kpc"]
    reference = sampled_hi(exact, radius)
    calculated = interpolated_profile(bank, angle)["hi_msun_pc2"]
    difference = calculated - reference
    significant = reference > 0.05
    return {"name": bank["name"], "inclination_deg": angle,
            "max_absolute_sigma_error_msun_pc2": float(np.max(np.abs(difference))),
            "max_relative_error_above_005": float(np.max(np.abs(difference[significant] / reference[significant]))),
            "area_weighted_absolute_fraction": float(np.sum(radius * np.abs(difference)) / np.sum(radius * reference)),
            "scope": "Profile interpolation diagnostic; force interpolation must be checked separately"}
