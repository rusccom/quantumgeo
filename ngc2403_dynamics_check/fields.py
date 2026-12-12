"""Analytic physical polar velocity derivatives and inertial Euler acceleration."""
import numpy as np


def velocity_jet(radius, theta, profile):
    v, vp, vpp = (profile["V"](radius, nu=order) for order in range(3))
    a, ap = (profile["A"](radius, nu=order) for order in range(2))
    t, tp, tpp = (profile["T"](radius, nu=order) for order in range(3))
    cosine, sine = np.cos(2 * (theta - profile["phase"])), np.sin(2 * (theta - profile["phase"]))
    harmonic = tp + t / radius - 2 * a / radius
    derivative = tpp + tp / radius - t / radius**2 - 2 * ap / radius + 2 * a / radius**2
    return {"R": radius, "V": v, "u": -a * sine, "v": v - t * cosine,
            "u_R": -ap * sine, "v_R": vp - tp * cosine, "u_theta": -2 * a * cosine,
            "v_theta": 2 * t * sine, "div": (-ap - a / radius + 2 * t / radius) * sine,
            "omega": vp + v / radius - harmonic * cosine,
            "omega_R": vpp + vp / radius - v / radius**2 - derivative * cosine,
            "omega_theta": 2 * harmonic * sine,
            "gravity_scale": v**2 / radius, "curl_scale": v**2 / radius**2}


def dynamics(jet, pattern_speed, log_density_gradient, sound_speed):
    radius, u, v = jet["R"], jet["u"], jet["v"]
    rotating = v / radius - pattern_speed
    radial = u * jet["u_R"] + rotating * jet["u_theta"] - v**2 / radius
    angular = u * jet["v_R"] + rotating * jet["v_theta"] + u * v / radius
    curl = u * jet["omega_R"] + rotating * jet["omega_theta"] + jet["omega"] * jet["div"]
    return {"g_R": radial + sound_speed**2 * log_density_gradient, "g_phi": angular,
            "curl": curl, "continuity_per_density": jet["div"] + u * log_density_gradient,
            "pressure_acceleration": sound_speed**2 * log_density_gradient}


def evaluate(profile, density, coordinates, settings):
    radius, theta = coordinates
    jet = velocity_jet(radius, theta, profile)
    gradient = density["log_surface"](radius, nu=1)
    return jet, dynamics(jet, settings["pattern_speed"], gradient, settings["sound_speed"])
