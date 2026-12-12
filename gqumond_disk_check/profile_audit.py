"""Photometry, interpolation and Newtonian component checks for the observed disks."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from gqumond_disk_check.data_loader import DATA, GALAXIES
from gqumond_disk_check.density_profile import profile_mass, radial_profile, surface_density, volume_density
from gqumond_disk_check.disk_model import build_model, component_field
from gqumond_disk_check.evaluation import model_data


def global_luminosity(name):
    lines = (DATA / "SPARC_Lelli2016c.mrt").read_text().splitlines()
    fields = next(line.split() for line in lines if line[:11].strip() == name)
    return {"luminosity_lsun": float(fields[7]) * 1e9,
            "luminosity_error_lsun": float(fields[8]) * 1e9}


def interpolation_extrema(profile):
    spline = profile["spline"]
    extrema = spline.derivative().roots(extrapolate=False)
    extrema = extrema[np.isfinite(extrema) & (extrema > 0) & (extrema < spline.x[-1])]
    index = np.clip(np.searchsorted(spline.x, extrema) - 1, 0, len(spline.x) - 2)
    left, right, value = spline(spline.x[index]), spline(spline.x[index + 1]), spline(extrema)
    above = np.maximum(0, np.exp(value - np.maximum(left, right)) - 1)
    below = np.maximum(0, 1 - np.exp(value - np.minimum(left, right)))
    return {"largest_above_neighbor_max_fraction": float(above.max(initial=0)),
            "largest_below_neighbor_min_fraction": float(below.max(initial=0)),
            "extrema_radius_kpc": extrema.tolist(),
            "extrema_surface_per_pc2": (np.exp(value) / 1e6).tolist()}


def profile_partitions(profile, first_radius):
    last, slope, sigma = [profile[key] for key in ("last_radius", "tail_slope", "last_surface")]
    total = profile_mass(profile)
    tail = 2 * np.pi * sigma * (1 / slope ** 2 - last / slope)
    inner = quad(lambda r: 2 * np.pi * r * surface_density(r, profile), 0, first_radius)[0]
    return {"total_integral": total, "unresolved_core_fraction": inner / total,
            "exponential_tail_fraction": tail / total,
            "tail_efolding_kpc": -1 / slope,
            "tail_join_log_second_derivative_jump_kpc2": float(-profile["spline"](last, 2))}


def density_check(profile, height):
    radius = np.linspace(0, profile["last_radius"], 1001)
    density = volume_density(radius, np.linspace(0, 1, 257), profile, height)
    return {"all_finite": bool(np.isfinite(density).all()),
            "all_nonnegative": bool((density >= 0).all()),
            "midplane_strictly_positive": bool((density[:, 0] > 0).all()),
            "maximum_density_per_kpc3": float(density.max())}


def profile_check(component, height):
    profile = radial_profile(component["radius_kpc"], component["surface"] * 1e6)
    return {"first_observed_radius_kpc": float(component["radius_kpc"][0]),
            "last_positive_observed_radius_kpc": float(profile["last_radius"]),
            "last_surface_per_pc2": float(profile["last_surface"] / 1e6),
            "partitions": profile_partitions(profile, component["radius_kpc"][0]),
            "interpolation": interpolation_extrema(profile),
            "density": density_check(profile, height)}


def signed_velocity(model, force, radius):
    acceleration = CubicSpline(np.log(model["radius"]), force)(np.log(radius))
    return np.sign(acceleration) * np.sqrt(np.abs(radius * acceleration))


def velocity_comparison(calculated, reference):
    difference = calculated - reference
    valid = np.abs(reference) > 5
    return {"rms_difference_km_s": float(np.sqrt(np.mean(difference ** 2))),
            "max_absolute_difference_km_s": float(np.max(np.abs(difference))),
            "median_fractional_difference_above_5kms": float(np.median(difference[valid] / reference[valid])),
            "max_fractional_difference_above_5kms": float(np.max(np.abs(difference[valid] / reference[valid]))),
            "calculated_signed_km_s": calculated.tolist(), "sparc_signed_km_s": reference.tolist()}


def hi_component(model, data):
    if np.max(data["gas"]["h2_msun_pc2"]) == 0:
        return model["gas"]
    profile = {"radius_kpc": data["gas"]["radius_kpc"], "surface": data["gas"]["hi_msun_pc2"]}
    return component_field(profile, data["gas_height_kpc"], (model["radius"], model["angular"]))


def component_comparisons(model, data):
    observed = data["observations"]
    radius = observed["radius_kpc"]
    stellar = signed_velocity(model, model["stars"]["force"], radius)
    total = signed_velocity(model, model["gas"]["force"], radius)
    hi = signed_velocity(model, hi_component(model, data)["force"], radius)
    return {"radius_kpc": radius.tolist(),
            "stars_unit_mass_to_light": velocity_comparison(stellar, observed["disk_kms"]),
            "gas_hi_helium_and_h2": velocity_comparison(total, observed["gas_kms"]),
            "gas_hi_helium_only": velocity_comparison(hi, observed["gas_kms"])}


def atomic_mass_comparison(data):
    gas = data["gas"]
    profile = radial_profile(gas["radius_kpc"], gas["hi_msun_pc2"] * 1e6)
    hi_mass = profile_mass(profile) / 1.36
    reference = data["metadata"]["sparc_hi_mass_msun"]
    return {"helium_multiplier": 1.36, "hi_mass_solar": hi_mass,
            "sparc_hi_mass_solar": reference, "profile_to_sparc_hi_mass_ratio": hi_mass / reference}


def galaxy_audit(name, settings):
    data = model_data(name)
    model = build_model(data, settings)
    stars = profile_check(data["stars"], data["star_height_kpc"])
    gas = profile_check(data["gas"], data["gas_height_kpc"])
    luminosity = global_luminosity(name)
    luminosity["profile_to_global_ratio"] = stars["partitions"]["total_integral"] / luminosity["luminosity_lsun"]
    gas["rotation_curve_points_beyond_profile"] = int(np.sum(data["observations"]["radius_kpc"] > gas["last_positive_observed_radius_kpc"]))
    gas["last_rotation_curve_radius_kpc"] = float(data["observations"]["radius_kpc"][-1])
    gas["atomic_mass"] = atomic_mass_comparison(data)
    return {"name": name, "stars": stars, "gas": gas, "luminosity": luminosity,
            "newtonian_components": component_comparisons(model, data)}


def run():
    settings = {"r_min": 1e-5, "r_max": 1000., "radial_count": 1601,
                "max_degree": 512, "angular_count": 1024, "height_factor": 1.}
    return {"settings": settings, "units": "kpc, km/s, Msun; stellar profile at M/L=1 in Lsun",
            "profile_convention": "C2 log spline within nodes; C1 join to assumed exponential outer tail; flat unresolved core boundary",
            "comparison_scope": "Different finite vertical profiles, sampled photometry and THINGS gas maps can differ from published SPARC component models",
            "galaxies": [galaxy_audit(name, settings) for name in GALAXIES]}


if __name__ == "__main__":
    destination = Path(__file__).parent / "results" / "profile_audit.json"
    destination.write_text(json.dumps(run(), indent=2), encoding="utf-8")
    print(destination)
