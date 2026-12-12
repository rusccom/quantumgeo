"""Positive latent brightness, convolved once with the recorded elliptical beam."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from gqumond_kinematics_check.map_loader import beam_parameters, sky_offsets
from gqumond_kinematics_check.ring_geometry import disk_coordinates


def beam_stencil(header, sampling=1):
    beam = beam_parameters(header)
    sigma = beam["major_arcsec"] / np.sqrt(8 * np.log(2))
    half = int(np.ceil(5 * sigma / (abs(header["CDELT2"]) * 3600)))
    offsets = np.arange(-half * sampling, half * sampling + 1) / sampling
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    x, y = header["CRPIX1"] - 1, header["CRPIX2"] - 1
    east, north = sky_offsets(header, (np.array([y, y, y + 1]), np.array([x, x + 1, x])))
    de = dx * (east[1] - east[0]) + dy * (east[2] - east[0])
    dn = dx * (north[1] - north[0]) + dy * (north[2] - north[0])
    angle = np.deg2rad(beam["pa_deg"])
    major, minor = de * np.sin(angle) + dn * np.cos(angle), de * np.cos(angle) - dn * np.sin(angle)
    weight = np.exp(-4 * np.log(2) * ((major / beam["major_arcsec"])**2 + (minor / beam["minor_arcsec"])**2))
    return {"dy": dy, "dx": dx, "kernel": weight / weight.sum(), "beam": beam}


def latent_images(region, iterations=(10, 30)):
    observed = np.maximum(np.nan_to_num(region["image"], nan=0.), 0.)
    valid = np.isfinite(region["image"])
    kernel = beam_stencil(region["header"])["kernel"]
    normalization = np.maximum(fftconvolve(valid.astype(float), kernel, mode="same"), 1e-12)
    floor = max(float(observed.max()) * 1e-10, 1e-12)
    latent = np.maximum(observed, floor)
    output = {}
    for index in range(1, max(iterations) + 1):
        prediction = np.maximum(fftconvolve(latent, kernel, mode="same"), floor)
        ratio = np.where(valid, observed / prediction, 0.)
        latent *= np.maximum(fftconvolve(ratio, kernel, mode="same"), 0.) / normalization
        if index in iterations:
            reconvolved = fftconvolve(latent, kernel, mode="same")
            rms = np.sqrt(np.mean((reconvolved[valid] - observed[valid])**2))
            output[index] = {"image": latent.copy(), "relative_image_rms": float(rms / np.sqrt(np.mean(observed[valid]**2)))}
    return output


def sampled_image(image, coordinates):
    return map_coordinates(image, coordinates, order=1, mode="nearest", prefilter=False)


def emission_stamps(context, latent, sampling=1):
    region = context["region"]
    stencil = beam_stencil(region["header"], sampling)
    y = region["sample_y"][:, None] + stencil["dy"].ravel()
    x = region["sample_x"][:, None] + stencil["dx"].ravel()
    coordinates = np.array([y, x])
    weight = sampled_image(latent, coordinates) * stencil["kernel"].ravel()
    total = weight.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("A selected line has no positive beam-weighted emission")
    sky = {key: sampled_image(region[key], coordinates) for key in ("east", "north")}
    disk = disk_coordinates(sky, context["theory"])
    return {"radius": disk["radius"] * 3.16e3 / 206264.80624709636,
            "cosine": np.cos(disk["theta"]), "theta": disk["theta"], "weight": weight / total[:, None],
            "sampling": sampling, "stencil_size": weight.shape[1]}


def line_centers(stamps, curve):
    radius = stamps["radius"]
    amplitude = np.interp(radius, curve["radius"], curve["amplitude"])
    return curve["systemic_kms"] + amplitude * stamps["cosine"]
