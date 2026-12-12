"""Exact manufactured physical responses for the differential solver."""
import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import CubicSpline

from ngc2403_response_check.config import BASE
from ngc2403_response_check.linear_checks import linear_residuals
from ngc2403_response_check.solver import amplitudes, solve_response


def solid_body_control():
    radius = np.linspace(.5, 6., 2001)
    omega, scale, sound, epsilon = 30., 3., 10., .02
    phi = -epsilon * sound**2 * radius**2 / (2 * scale**2)
    background = {"force": CubicSpline(radius, (omega**2 + sound**2/scale**2)*radius),
                  "log_surface": CubicSpline(radius, -radius**2/(2*scale**2)),
                  "phi": CubicSpline(radius, phi), "sound_kms": sound}
    settings = BASE | {"outer_kpc": 6., "boundary": "velocity", "tolerance": 1e-8,
                       "edge_u_kms": (1j*epsilon*omega*.5, 1j*epsilon*omega*6.)}
    expected = {"U": 1j*epsilon*omega*radius, "V": -epsilon*omega*radius,
                "S": epsilon*radius**2/(2*scale**2), "W": np.zeros_like(radius)}
    return background, settings, radius, expected


def flat_reference(radius):
    velocity, length, sound = 110., 3., 10.
    coordinate = Polynomial([-.5/5.5, 1/5.5])
    polynomial = 2000 * (coordinate * (1-coordinate))**3
    w, wp, wpp = (polynomial.deriv(order)(radius) for order in range(3))
    u = 1j*(radius*wp+2*w)/velocity
    v = -(radius*wp/2+2*w)/velocity
    s = -(radius**2*wpp+3*radius*wp-2*w-(radius**2*wp+2*radius*w)/length)/(2*velocity**2)
    return {"U": u, "V": v, "S": s, "W": w, "phi": w-sound**2*s}


def flat_curve_control(boundary):
    radius = np.linspace(.5, 6., 4001)
    expected = flat_reference(radius)
    background = {"force": CubicSpline(radius, 110.**2/radius+10.**2/3.),
                  "log_surface": CubicSpline(radius, -radius/3.),
                  "phi": CubicSpline(radius, expected["phi"]), "sound_kms": 10.}
    settings = BASE | {"outer_kpc": 6., "boundary": boundary, "tolerance": 1e-8}
    return background, settings, radius, expected


def run_control(case):
    background, settings, radius, expected = case
    solved = solve_response(background, settings)
    if not solved["success"]:
        return {"success": False, "reason": solved["reason"], "domain": solved["domain"]}
    predicted = amplitudes(radius, solved)
    errors = {"max_"+key+"_error": float(np.max(np.abs(predicted[key]-expected[key]))) for key in ("U", "V", "S", "W")}
    return {"success": True, **errors, "original_equations": linear_residuals(solved),
            "mesh_nodes": solved["mesh_nodes"], "max_collocation_residual": solved["max_collocation_residual"],
            "within_target": max(errors["max_U_error"], errors["max_V_error"]) < 1e-4 and errors["max_S_error"] < 1e-6}


def analytic_controls():
    return {"solid_body_D_zero": run_control(solid_body_control()),
            "flat_density_edges": run_control(flat_curve_control("density")),
            "flat_velocity_edges": run_control(flat_curve_control("velocity"))}
