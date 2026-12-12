"""Independent Cartesian checks of the exact Euler and continuity balances."""
import numpy as np


def fields(model, positions):
    x, y = positions.T
    a, b = model["a_kms_kpc"], model["b_kms_kpc"]
    sx, sy, sound = model["sx_kpc"], model["sy_kpc"], model["sound_kms"]
    density = model["sigma0"] * np.exp(-.5 * (x**2 / sx**2 + y**2 / sy**2))
    velocity = np.column_stack((-a * y, b * x))
    log_gradient = np.column_stack((-x / sx**2, -y / sy**2))
    gradient = np.array([[0., -a], [b, 0.]])
    acceleration = velocity @ gradient.T
    gravity = -positions * [model["potential_x_kms2_kpc2"], model["potential_y_kms2_kpc2"]]
    return density, velocity, log_gradient, acceleration, gravity - sound**2 * log_gradient


def balance_report(model):
    xx, yy = np.meshgrid(np.linspace(-5., 5., 101), np.linspace(-5., 5., 101))
    positions = np.column_stack((xx.ravel(), yy.ravel()))
    density, velocity, gradient, acceleration, force = fields(model, positions)
    continuity = density * np.sum(velocity * gradient, axis=1)
    scale = max(float(np.max(density)) * np.sqrt(model["a_kms_kpc"] * model["b_kms_kpc"]), 1e-15)
    euler_scale = max(float(np.max(np.abs(acceleration))), 1e-15)
    return {"max_scaled_continuity_residual": float(np.max(np.abs(continuity)) / scale),
            "max_relative_euler_residual": float(np.max(np.abs(acceleration - force)) / euler_scale),
            "positive_density": bool(np.all(density > 0)),
            "positive_potential_eigenvalues": bool(min(model["potential_x_kms2_kpc2"], model["potential_y_kms2_kpc2"]) > 0),
            "domain_physical_kpc": [-5., 5.], "stationary_pattern_speed_kms_kpc": 0.}
