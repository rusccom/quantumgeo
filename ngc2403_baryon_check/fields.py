"""Shared Poisson solver, fixed final parameters, independently changed photometry."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.action_field import disk_forces
from gqumond_disk_check.disk_model import component_potential
from gqumond_disk_check.inclination_profiles import direct_profile
from gqumond_disk_check.multipoles import midplane_force, potential_jet
from gqumond_disk_check.nuisance_bank import make_grid
from gqumond_disk_check.synthetic_reprojection import reprojected_component
from ngc2403_baryon_check.config import NAME


def signed_velocity(grid, potential, samples):
    force = midplane_force(grid[0], potential, grid[1])
    acceleration = CubicSpline(np.log(grid[0]), force)(np.log(samples))
    return np.sign(acceleration) * np.sqrt(np.abs(samples * acceleration))


def gas_component(data, grid, inclination):
    if np.any(data["gas"]["h2_msun_pc2"] != 0):
        raise ValueError("Baseline NGC2403 is HI-only; molecular sensitivity is separate")
    profile = direct_profile(NAME, inclination)
    component = {"radius_kpc": profile["radius_kpc"], "surface": profile["hi_msun_pc2"]}
    potential, mass = component_potential(component, data["gas_height_kpc"], grid)
    return {"potential": potential, "mass_with_helium_msun": mass,
            "last_radius_kpc": float(component["radius_kpc"][-1]),
            "last_surface_msun_pc2": float(component["surface"][-1])}


def field_context(data, fit, settings):
    grid = make_grid(settings)
    nominal = data["metadata"]["inclination_deg"]
    changed = fit["parameters"]["inclination"]
    ratio = np.cos(np.deg2rad(changed)) / np.cos(np.deg2rad(nominal))
    return {"grid": grid, "data": data, "fit": fit, "cosine_ratio": ratio,
            "nominal_gas": gas_component(data, grid, nominal),
            "final_gas": gas_component(data, grid, changed)}


def stellar_fields(component, context):
    height, grid = context["data"]["star_height_kpc"], context["grid"]
    nominal, mass = component_potential(component, height, grid)
    changed = reprojected_component(component, context["cosine_ratio"])
    final, final_mass = component_potential(changed, height, grid)
    return {"nominal": nominal, "final": final, "luminosity_lsun": mass,
            "inclined_luminosity_lsun": final_mass}


def final_forces(stars, context):
    fit, grid = context["fit"], context["grid"]
    parameters = fit["parameters"]
    combined = {key: parameters["ml"] * value + parameters["hi"] * context["final_gas"]["potential"][key]
                for key, value in stars["final"].items()}
    jet = potential_jet(grid[0], combined, grid[1])
    action = {"a0": fit["a0_m_s2"] * 3.085677581491367e13,
              "ell": 0.0001 / parameters["d"]}
    return disk_forces(grid[0], jet, grid[1], action)


def projected_curves(forces, context, samples):
    radius, parameters = context["grid"][0], context["fit"]["parameters"]
    projection = np.sin(np.deg2rad(parameters["inclination"])) / np.sin(np.deg2rad(63))
    scale = np.sqrt(parameters["d"]) * projection
    fields = {"qumond": forces["qumond"], "gqumond": forces["qumond"] + forces["delta"]}
    curves = {}
    for key, force in fields.items():
        acceleration = CubicSpline(np.log(radius), force)(np.log(samples))
        if np.any(acceleration <= 0):
            raise ValueError("Circular speed undefined for nonpositive total radial force")
        curves[key] = np.sqrt(samples * acceleration) * scale
    return curves


def evaluate_component(component, context, samples):
    stars = stellar_fields(component, context)
    observations = context["data"]["observations"]["radius_kpc"]
    curves = projected_curves(final_forces(stars, context), context, samples)
    return {"curves": curves, "luminosity_lsun": stars["luminosity_lsun"],
            "inclined_luminosity_lsun": stars["inclined_luminosity_lsun"],
            "newtonian_star_unit_ml_kms": signed_velocity(context["grid"], stars["nominal"], observations),
            "newtonian_gas_kms": signed_velocity(context["grid"], context["nominal_gas"]["potential"], observations)}
