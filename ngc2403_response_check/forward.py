"""Physical HI emission through the same sech-squared source height and beam."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_hermitenorm, roots_legendre

from ngc2403_forward_check.spectra import mixture_chunk
from ngc2403_recovery_check.sky import beam_covariance, quadrature_positions, sky_transform
from ngc2403_response_check.background import background_values
from ngc2403_response_check.solver import amplitudes
from ngc2403_response_check.validity import response_diagnostics
from ngc2403_response_check.config import CRITERIA


def gas_source_closure(source, solved):
    if "gas_surface2_msun_pc2" not in source:
        return {"coupled_source_supplied": False, "passes": True}
    radius = source["radius_kpc"]
    inside = (radius > solved["settings"]["inner_kpc"]) & (radius < solved["settings"]["outer_kpc"])
    current = source["gas_surface2_msun_pc2"][inside]/source["gas_hi_surface0_msun_pc2"][inside]
    predicted = amplitudes(radius[inside], solved)["S"]
    residual = float(np.max(abs(predicted-current))/max(np.max(abs(predicted)), np.max(abs(current)), 1e-10))
    return {"coupled_source_supplied": True, "relative_max_density_residual": residual,
            "passes": residual < CRITERIA["feedback_relative_tolerance"]}


def check_response(source, solved):
    diagnostics = response_diagnostics(solved)
    if not diagnostics["valid_linear_response"]:
        raise ValueError("Physical forward requires a valid small, positive linear response")
    radius = source["radius_kpc"]
    within = (radius >= solved["settings"]["inner_kpc"]) & (radius <= solved["settings"]["outer_kpc"])
    expected = source["gas_hi_surface0_msun_pc2"][within]
    actual = np.exp(solved["background"]["log_surface"](radius[within]))
    if np.max(np.abs(actual / expected - 1)) > 1e-8:
        raise ValueError("Response equilibrium and forward HI source densities differ")
    closure = gas_source_closure(source, solved)
    if not closure["passes"]:
        raise ValueError("Predicted emission density and supplied gravitational gas source are inconsistent")
    return diagnostics | {"gas_source_closure": closure}


def physical_plan(context, source, solved, settings):
    angle = np.deg2rad(context["theory"]["inclination_deg"])
    beam = context["sky"]["beam"]
    frequency = context["region"]["header"]["RESTFREQ"] / 1e9
    kelvin_per_jy = 1.222e6 / (frequency**2 * beam["major_arcsec"] * beam["minor_arcsec"])
    node, weight = roots_legendre(settings["vertical_nodes"])
    return {"axis": context["axis"], "sin": np.sin(angle), "cos": np.cos(angle),
            "z": source["gas_height_kpc"] * np.arctanh(node), "zweight": weight / 2,
            "height_kpc": source["gas_height_kpc"], "kelvin_per_jy": kelvin_per_jy,
            "factor": 1 / (.020 * kelvin_per_jy * np.cos(angle)),
            "mode": solved["settings"]["mode"], "width": solved["settings"]["sound_kms"],
            "systemic": context["theory"]["systemic_kms"],
            "surface": CubicSpline(source["radius_kpc"], np.log(source["gas_hi_surface0_msun_pc2"]))}


def projected_flow(radius, solved):
    background = background_values(radius, solved["background"])
    if np.any(~np.isfinite(background["omega2"])) or np.any(background["omega2"] <= 0):
        raise ValueError("Nonpositive/nonfinite pressure-supported Omega squared on a quadrature ray; no clipping allowed")
    values = {key: np.zeros(radius.shape, dtype=complex) for key in ("U", "V", "S")}
    inside = (radius >= solved["settings"]["inner_kpc"]) & (radius <= solved["settings"]["outer_kpc"])
    response = amplitudes(radius[inside], solved)
    for key in values:
        values[key][inside] = response[key]
    return values | {"v0": radius * background["omega"], "exterior": ~inside}


def emission_layer(positions, solved, plan, height):
    x = positions[:, :, 0]
    y = (positions[:, :, 1] + height * plan["sin"]) / plan["cos"]
    radius, theta = np.hypot(x, y), np.arctan2(y, x)
    values = projected_flow(radius, solved)
    phase = np.exp(1j * plan["mode"] * theta)
    fraction = 1 + np.real(values["S"] * phase)
    if np.any(~np.isfinite(fraction)) or np.any(fraction <= 0):
        raise ValueError("Nonpositive/nonfinite HI density; no density clipping allowed")
    radial = np.real(values["U"] * phase)
    tangential = values["v0"] + np.real(values["V"] * phase)
    centers = plan["systemic"] + plan["sin"] * (tangential * np.cos(theta) + radial * np.sin(theta))
    flux = np.exp(plan["surface"](radius)) * fraction * plan["factor"]
    return centers, flux, values["exterior"], float(radius.min()), float(radius.max())


def render_block(positions, solved, plan):
    profiles = np.zeros((len(positions), len(plan["axis"])))
    total, exterior = np.zeros(len(positions)), np.zeros(len(positions))
    minimum, maximum = np.inf, 0.
    for height, weight in zip(plan["z"], plan["zweight"]):
        centers, flux, outside, low, high = emission_layer(positions, solved, plan, height)
        brightness = flux * plan["kernel"] * weight
        profiles += mixture_chunk(centers, brightness, plan["axis"], plan["width"])
        total += brightness.sum(axis=1)
        exterior += (brightness * outside).sum(axis=1)
        minimum, maximum = min(minimum, low), max(maximum, high)
    return {"profiles": profiles, "flux": total, "exterior_flux": exterior,
            "minimum_radius": minimum, "maximum_radius": maximum}


def render_diagnostics(blocks, plan, settings):
    total = np.concatenate([block["flux"] for block in blocks])
    exterior = np.concatenate([block["exterior_flux"] for block in blocks])
    maximum = float(np.max(exterior / total))
    return {"sample_count": len(total), "vertical_nodes": settings["vertical_nodes"],
            "beam_quadrature": settings["beam_quadrature"], "beam_order": settings["beam_order"],
            "beam_sampling_per_pixel": settings["beam_sampling"], "gas_height_kpc": plan["height_kpc"],
            "kelvin_per_jy_beam": float(plan["kelvin_per_jy"]), "line_dispersion_kms": plan["width"],
            "radius_range_kpc": [min(block["minimum_radius"] for block in blocks), max(block["maximum_radius"] for block in blocks)],
            "total_exterior_flux_fraction": float(exterior.sum()/total.sum()),
            "max_per_ray_exterior_flux_fraction": maximum, "boundary_sensitive": maximum > .01,
            "exterior": "Outside the solved annulus S=U=V=0; same atomic density and pressure-supported monopole. The velocity can jump at the boundary and Euler is not solved across it. No BVP extrapolation.",
            "closure": "Height-independent 2D velocities; sech^2(z/h)/(2h) density integrated with u=tanh(z/h), weights du/2. Same source height; no vertical hydrostatic solution.",
            "normalization": "HI+He surface / (cos(i)*0.020*K_per_Jy), normalized restoring beam and exact channel average. No per-ray flux adjustment; returned spectra divided by measured noise."}


def gaussian_positions(context, order):
    node, weight = roots_hermitenorm(order)
    x, y = np.meshgrid(node, node, indexing="ij")
    offsets = np.column_stack([x.ravel(), y.ravel()]) @ np.linalg.cholesky(beam_covariance(context)).T
    sky = np.column_stack([context["sky"][key][context["indices"]] for key in ("east", "north")])
    centers = sky @ sky_transform(context).T
    return centers[:, None, :] + offsets[None, :, :], np.outer(weight, weight).ravel() / (2*np.pi)


def beam_positions(context, settings):
    if settings["beam_quadrature"] == "hermite":
        return gaussian_positions(context, settings["beam_order"])
    if settings["beam_quadrature"] == "pixels":
        return quadrature_positions(context, settings["beam_sampling"])
    raise ValueError("beam_quadrature must be hermite or pixels")


def rendering_inputs(context, source, solved, settings):
    settings = {"vertical_nodes": 24, "beam_sampling": 1, "block_size": 4,
                "beam_quadrature": "hermite", "beam_order": 17} | (settings or {})
    indices = np.asarray(settings.get("indices", np.arange(len(context["indices"]))), dtype=int)
    noise = np.asarray(context["noise_jy_beam"])[indices]
    if np.any(~np.isfinite(noise)) or np.any(noise <= 0):
        raise ValueError("A positive measured Jy/beam noise is required for every selected spectrum")
    plan = physical_plan(context, source, solved, settings)
    positions, plan["kernel"] = beam_positions(context, settings)
    return positions[indices], noise, plan, settings


def render_response(context, source, solved, settings=None):
    """Return noise-unit spectra and diagnostics; indices select rows of the783."""
    validity = check_response(source, solved)
    positions, noise, plan, settings = rendering_inputs(context, source, solved, settings)
    size = settings["block_size"]
    blocks = [render_block(positions[start:start+size], solved, plan) for start in range(0, len(positions), size)]
    profiles = np.concatenate([block["profiles"] for block in blocks]) / noise[:, None]
    diagnostics = render_diagnostics(blocks, plan, settings) | {"gas_source_closure": validity["gas_source_closure"]}
    return {"profiles": profiles, "diagnostics": diagnostics}
