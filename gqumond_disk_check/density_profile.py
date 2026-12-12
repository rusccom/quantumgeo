"""Smooth, finite-thickness deprojections of measured surface-density profiles."""
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline


def radial_profile(radius, surface, tail_factor=1.0):
    valid = (np.asarray(surface) > 0) & np.isfinite(surface)
    r, sigma = np.asarray(radius)[valid], np.asarray(surface)[valid]
    order = np.argsort(r)
    r, sigma = r[order], sigma[order]
    slope = tail_factor * min(np.polyfit(r[-min(5, len(r)):], np.log(sigma[-min(5, len(r)):]), 1)[0], -1 / r[-1])
    if r[0] > 0:
        r, sigma = np.r_[0.0, r], np.r_[sigma[0], sigma]
    spline = CubicSpline(r, np.log(sigma), bc_type=((1, 0.0), (1, slope)))
    return {"spline": spline, "last_radius": r[-1], "last_surface": sigma[-1], "tail_slope": slope}


def surface_density(radius, profile):
    limit = profile["last_radius"]
    inner = np.exp(profile["spline"](np.clip(radius, 0, limit)))
    outer = profile["last_surface"] * np.exp(profile["tail_slope"] * np.maximum(radius - limit, 0))
    return np.where(radius <= limit, inner, outer)


def profile_mass(profile):
    last, slope, sigma = [profile[key] for key in ("last_radius", "tail_slope", "last_surface")]
    inner = quad(lambda r: 2 * np.pi * r * surface_density(r, profile), 0, last,
                 epsabs=1e-4, epsrel=1e-7, limit=200)[0]
    outer = 2 * np.pi * sigma * (1 / slope ** 2 - last / slope)
    return inner + outer


def volume_density(radius, cosine, profile, height):
    cylindrical = radius[:, None] * np.sqrt(1 - cosine ** 2)
    z = radius[:, None] * cosine
    exponential = np.exp(-2 * np.abs(z / height))
    vertical = 2 * exponential / (height * (1 + exponential) ** 2)
    return surface_density(cylindrical, profile) * vertical
