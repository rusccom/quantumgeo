"""Explicit finite-annulus gas gravity closure, with no positivity clipping."""
import numpy as np

from ngc2403_gravity_response import prepare_background, solve_response as gravity_response
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import CRITERIA
from ngc2403_response_check.solver import amplitudes, solve_response
from ngc2403_response_check.validity import response_diagnostics


def gas_density_mode(source, solved):
    radius, settings = source["radius_kpc"], solved["settings"]
    inside = (radius > settings["inner_kpc"]) & (radius < settings["outer_kpc"])
    density = np.zeros_like(radius, dtype=complex)
    density[inside] = source["gas_hi_surface0_msun_pc2"][inside]*amplitudes(radius[inside], solved)["S"]
    return density


def coupled_state(prepared, density, settings):
    potential = gravity_response(prepared, gas2=density)
    solved = solve_response(make_background(prepared["source"], potential, settings), settings)
    return potential, solved, response_diagnostics(solved)


def feedback_step(source, density, solved):
    target = gas_density_mode(source, solved)
    surface = source["gas_hi_surface0_msun_pc2"]
    residual = float(np.max(abs((target-density)/surface)))
    scale = max(float(np.max(abs(target/surface))), 1e-12)
    return target, {"relative_density_fixed_point_residual": residual/scale,
                    "absolute_surface_fraction_residual": residual}


def close_gas_gravity(source, settings, gravity_settings=None):
    if settings["boundary"] != "density":
        raise ValueError("This finite-annulus closure requires S=0 at both edges")
    prepared, density = prepare_background(source, gravity_settings), np.zeros_like(source["radius_kpc"], dtype=complex)
    history, converged, reason = [], False, "iteration_limit_not_an_existence_test"
    for iteration in range(CRITERIA["feedback_iterations"]):
        potential, solved, report = coupled_state(prepared, density, settings)
        if not report["valid_linear_response"]:
            reason = "response_left_declared_linear_regime"
            break
        target, difference = feedback_step(source, density, solved)
        history.append({"iteration": iteration, **difference, "max_density_fraction": report["whole_domain"]["max_density_fraction"]})
        if difference["relative_density_fixed_point_residual"] < CRITERIA["feedback_relative_tolerance"]:
            converged, reason = True, "fixed_point_tolerance_met"
            break
        if iteration+1 < CRITERIA["feedback_iterations"]:
            density += CRITERIA["feedback_relaxation"]*(target-density)
    return {"converged": converged, "reason": reason, "history": history, "gas2": density,
            "potential": potential, "solved": solved, "diagnostics": report}
