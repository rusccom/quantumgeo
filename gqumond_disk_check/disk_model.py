"""Newtonian fields from finite stellar and gas disks in kpc, km/s, solar masses."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.density_profile import profile_mass, radial_profile, volume_density
from gqumond_disk_check.multipoles import angular_grid, midplane_force, poisson, potential_jet

GRAVITY = 4.30091727003628e-6


def component_potential(profile_data, height, grid):
    radius, angular = grid
    profile = radial_profile(profile_data["radius_kpc"], np.asarray(profile_data["surface"]) * 1e6,
                             profile_data.get("tail_factor", 1.0))
    density = volume_density(radius, angular["cosine"], profile, height)
    potential = poisson(radius, 4 * np.pi * GRAVITY * density, angular)
    return potential, profile_mass(profile)


def component_field(profile_data, height, grid):
    radius, angular = grid
    potential, mass = component_potential(profile_data, height, grid)
    return {"jet": potential_jet(radius, potential, angular),
            "force": midplane_force(radius, potential, angular),
            "mass_solar": mass, "height_kpc": height}


def build_model(data, settings):
    radius = np.geomspace(settings["r_min"], settings["r_max"], settings["radial_count"])
    angular = angular_grid(settings["max_degree"], settings["angular_count"])
    height = settings["height_factor"]
    stars = component_field(data["stars"], data["star_height_kpc"] * height, (radius, angular))
    gas_profile = data["gas"] | {"tail_factor": settings.get("gas_tail_factor", 1.0)}
    gas_profile["surface"] = (data["gas"]["hi_msun_pc2"] * settings.get("hi_factor", 1.0)
                              + data["gas"]["h2_msun_pc2"])
    gas = component_field(gas_profile, data["gas_height_kpc"] * height, (radius, angular))
    return {"radius": radius, "angular": angular, "stars": stars, "gas": gas}


def combined_jet(model, mass_to_light):
    return {key: mass_to_light * values + model["gas"]["jet"][key]
            for key, values in model["stars"]["jet"].items()}


def at_observations(model, force, observed_radius):
    acceleration = CubicSpline(np.log(model["radius"]), force)(np.log(observed_radius))
    return np.sqrt(np.maximum(np.asarray(observed_radius) * acceleration, 0))


def baseline_component_check(model, data):
    radius = data["observations"]["radius_kpc"]
    stars = at_observations(model, model["stars"]["force"], radius)
    gas = at_observations(model, model["gas"]["force"], radius)
    return {"star_mass_at_unit_ml_solar": model["stars"]["mass_solar"],
            "gas_mass_solar": model["gas"]["mass_solar"],
            "star_height_kpc": model["stars"]["height_kpc"],
            "gas_height_kpc": model["gas"]["height_kpc"],
            "disk_velocity_km_s": stars.tolist(), "gas_velocity_km_s": gas.tolist()}
