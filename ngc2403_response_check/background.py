"""The same physical gas density defines equilibrium, pressure and emission."""
import numpy as np
from scipy.interpolate import CubicSpline


def make_background(source, potential, settings):
    radius = source["radius_kpc"]
    surface = source["gas_hi_surface0_msun_pc2"]
    if np.any(surface <= 0):
        raise ValueError("The equilibrium atomic gas density must be positive")
    return {"force": CubicSpline(potential["radius_kpc"], potential["g0_kms2_kpc"]),
            "log_surface": CubicSpline(radius, np.log(surface)),
            "phi": CubicSpline(potential["radius_kpc"], potential["phi2_kms2"]),
            "sound_kms": settings["sound_kms"]}


def background_values(radius, background):
    sound = background["sound_kms"]
    force, gradient = background["force"](radius), background["log_surface"](radius, 1)
    omega2 = (force + sound**2 * gradient) / radius
    kappa2 = 3 * force / radius + background["force"](radius, 1)
    kappa2 += sound**2 * (3 * gradient / radius + background["log_surface"](radius, 2))
    return {"omega2": omega2, "omega": np.sqrt(np.maximum(omega2, 0)), "kappa2": kappa2,
            "log_gradient": gradient, "surface": np.exp(background["log_surface"](radius)),
            "force": force, "phi": background["phi"](radius)}


def lindblad_report(kappa2, shifted):
    tolerance = 1e-8
    difference = kappa2 - shifted**2
    scale = np.maximum(np.abs(kappa2), shifted**2)
    significant = np.abs(difference) > tolerance * scale
    signs = np.sign(difference[significant])
    return {"lindblad_turning_points_bracketed": int(np.count_nonzero(np.diff(signs))),
            "lindblad_relative_zero_tolerance": tolerance,
            "lindblad_near_zero_samples": int(np.count_nonzero(~significant))}


def domain_report(background, settings):
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 4001)
    values = background_values(radius, background)
    shifted = settings["mode"] * (values["omega"] - settings["pattern_kms_kpc"])
    corotation_free = bool(np.all(shifted > .5) or np.all(shifted < -.5))
    stable = bool(np.all(values["omega2"] > 0) and np.all(values["kappa2"] > 0))
    return {"stable_rotating_equilibrium": stable, "corotation_free": corotation_free,
            "minimum_omega2": float(np.min(values["omega2"])), "minimum_kappa2": float(np.min(values["kappa2"])),
            "minimum_abs_shifted_frequency_kms_kpc": float(np.min(np.abs(shifted))),
            "domain_physical_kpc": [settings["inner_kpc"], settings["outer_kpc"]]} | lindblad_report(values["kappa2"], shifted)
