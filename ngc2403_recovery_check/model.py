"""An exact stationary Gaussian tracer in a positive harmonic potential."""
import numpy as np


def physical_model(observed, inclination):
    log_flux, log_sx, log_sky_y, gradient, log_sound, systemic = observed
    cosine, sine = np.cos(np.deg2rad(inclination)), np.sin(np.deg2rad(inclination))
    sx, sy, sound = np.exp(log_sx), np.exp(log_sky_y) / cosine, np.exp(log_sound)
    b = gradient / sine
    a = b * sx**2 / sy**2
    return {"sigma0": np.exp(log_flux) * cosine, "sx_kpc": sx, "sy_kpc": sy,
            "a_kms_kpc": a, "b_kms_kpc": b, "sound_kms": sound, "inclination_deg": inclination,
            "systemic_kms": systemic, "potential_x_kms2_kpc2": a*b + sound**2/sx**2,
            "potential_y_kms2_kpc2": a*b + sound**2/sy**2}


def observable_parameters(model):
    cosine, sine = np.cos(np.deg2rad(model["inclination_deg"])), np.sin(np.deg2rad(model["inclination_deg"]))
    return np.array([np.log(model["sigma0"] / cosine), np.log(model["sx_kpc"]),
                     np.log(model["sy_kpc"] * cosine), model["b_kms_kpc"] * sine,
                     np.log(model["sound_kms"]), model["systemic_kms"]])


def monopole_speed(observed, inclination, radius=3.):
    model = physical_model(observed, inclination)
    return radius * np.sqrt((model["potential_x_kms2_kpc2"] + model["potential_y_kms2_kpc2"]) / 2)


def physical_vector(observed, inclination):
    model = physical_model(observed, inclination)
    return np.array([np.log(model["sigma0"]), np.log(model["sx_kpc"]), np.log(model["sy_kpc"]),
                     np.log(model["a_kms_kpc"]), np.log(model["sound_kms"]), model["systemic_kms"], inclination])


def physical_to_observed(values):
    sigma0, sx, sy, a, sound = np.exp(values[:5])
    cosine, sine = np.cos(np.deg2rad(values[6])), np.sin(np.deg2rad(values[6]))
    return np.array([np.log(sigma0 / cosine), np.log(sx), np.log(sy * cosine),
                     a * sy**2 / sx**2 * sine, np.log(sound), values[5]])
