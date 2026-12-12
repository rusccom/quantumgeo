"""Physical sightlines and positive conditional Gaussian vertical layers."""
import numpy as np
from scipy.special import roots_hermitenorm

from gqumond_disk_check.density_profile import surface_density
from ngc2403_forward_check.emission import beam_stencil, sampled_image


def sightlines(context, latent=None):
    region = context["region"]
    stencil = beam_stencil(region["header"]) if latent is not None else {"dy": np.zeros((1, 1)), "dx": np.zeros((1, 1)), "kernel": np.ones((1, 1))}
    y = region["sample_y"][:, None] + stencil["dy"].ravel()
    x = region["sample_x"][:, None] + stencil["dx"].ravel()
    coordinates = np.array([y, x])
    weight = np.ones_like(y) if latent is None else sampled_image(latent, coordinates) * stencil["kernel"].ravel()
    east, north = [sampled_image(region[key], coordinates) for key in ("east", "north")]
    pa = np.deg2rad(context["theory"]["pa_deg"])
    scale = 3.16e3 / 206264.80624709636
    return {"X": (east * np.sin(pa) + north * np.cos(pa)) * scale,
            "q": (-east * np.cos(pa) + north * np.sin(pa)) * scale,
            "weight": weight / weight.sum(axis=1)[:, None]}


def vertical_rule(fwhm, order, distance_ratio):
    if fwhm == 0:
        return np.zeros(1), np.ones(1)
    nodes, weights = roots_hermitenorm(order)
    return nodes * fwhm / (np.sqrt(8 * np.log(2)) * distance_ratio), weights / np.sqrt(2 * np.pi)


def layer_geometry(context, stamps, fwhm, order):
    z, weights = vertical_rule(fwhm, order, context["distance_ratio"])
    angle = np.deg2rad(context["theory"]["inclination_deg"])
    y = (stamps["q"][:, :, None] - z * np.sin(angle)) / np.cos(angle)
    x = stamps["X"][:, :, None]
    radius = np.hypot(x, y)
    density = surface_density(radius, context["radial_guide"]) * weights
    density /= density.sum(axis=2)[:, :, None]
    return {"radius": radius, "cosine": x / radius, "sine": y / radius,
            "weight": density * stamps["weight"][:, :, None]}


def centers(layer, curve, scenario, halo):
    angle = np.deg2rad(curve["inclination_deg"])
    vc = np.interp(layer["radius"], curve["radius"], curve["amplitude"]) / np.sin(angle)
    rotation = np.maximum(vc - scenario["lag_kms"], 0) if halo else vc
    radial = scenario["radial_kms"] if halo else 0.
    projected = rotation * layer["cosine"] + radial * layer["sine"]
    return curve["systemic_kms"] + np.sin(angle) * projected


def cold_midplane(context, stamps, curve):
    layer = layer_geometry(context, stamps, 0., 1)
    return centers(layer, curve, {}, False)[:, 0, 0]
