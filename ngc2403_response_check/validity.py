"""Explicit size and nonlinear Euler/continuity remainders of linear solutions."""
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_response_check.background import background_values
from ngc2403_response_check.config import CRITERIA
from ngc2403_response_check.linear_checks import linear_residuals
from ngc2403_response_check.solver import amplitudes


def perturbation_sizes(radius, solved):
    values = amplitudes(radius, solved)
    density = float(np.max(np.abs(values["S"])))
    speed = np.maximum(np.abs(values["U"]), np.abs(values["V"])) / values["v0"]
    return {"domain_kpc": [float(radius[0]), float(radius[-1])], "max_density_fraction": density,
            "minimum_surface_fraction_all_angles": 1-density, "positive_density": density < 1,
            "max_velocity_fraction": float(np.max(speed)),
            "max_radial_velocity_kms": float(np.max(np.abs(values["U"]))),
            "max_tangential_velocity_kms": float(np.max(np.abs(values["V"]))) }


def physical_fields(radius, solved):
    values, settings = amplitudes(radius, solved), solved["settings"]
    phase = np.exp(1j*settings["mode"]*np.linspace(0, 2*np.pi, 192, endpoint=False))
    perturb = {key: np.real(values[key][:, None]*phase) for key in ("U", "V", "S")}
    angular = {key: np.real(1j*settings["mode"]*values[key][:, None]*phase) for key in ("U", "V", "S")}
    hprime, uprime = solved["solution"](radius, 1)
    derivative = {"U": settings["sound_kms"]*uprime,
                  "S": hprime-solved["background"]["phi"](radius, 1)/settings["sound_kms"]**2,
                  "V": CubicSpline(radius, values["V"])(radius, 1)}
    radial = {key: np.real(value[:, None]*phase) for key, value in derivative.items()}
    return values, perturb, angular, radial, phase


def nonlinear_equations(radius, solved):
    values, p, a, d, phase = physical_fields(radius, solved)
    bg, settings = solved["background"], solved["settings"]
    r, speed = radius[:, None], values["v0"][:, None]+p["V"]
    logradial = bg["log_surface"](radius, 1)[:, None]+d["S"]/(1+p["S"])
    logangular = a["S"]/(1+p["S"])
    omega_p, cs2 = settings["pattern_kms_kpc"], settings["sound_kms"]**2
    radial = -omega_p*a["U"]+p["U"]*d["U"]+speed*a["U"]/r-speed**2/r
    radial += bg["force"](radius)[:, None]+np.real(bg["phi"](radius, 1)[:, None]*phase)+cs2*logradial
    tangent = -omega_p*a["V"]+p["U"]*(CubicSpline(radius, values["v0"])(radius, 1)[:, None]+d["V"])
    tangent += speed*a["V"]/r+p["U"]*speed/r+cs2*logangular/r
    tangent += np.real(1j*settings["mode"]*bg["phi"](radius)[:, None]*phase)/r
    continuity = -omega_p*logangular+d["U"]+p["U"]/r+a["V"]/r+p["U"]*logradial+speed*logangular/r
    return radial, tangent, continuity


def nonlinear_summary(radius, solved):
    radial, tangent, continuity = nonlinear_equations(radius, solved)
    values = background_values(radius, solved["background"])
    return {"max_euler_remainder_over_axisymmetric_force": float(np.max(np.hypot(radial, tangent)/np.abs(values["force"][:, None]))),
            "max_continuity_remainder_over_omega": float(np.max(np.abs(continuity)/values["omega"][:, None])),
            "angular_samples": 192, "radial_samples": len(radius),
            "scope": f"Exact isothermal equations evaluated on the single m={solved['settings']['mode']} response; other gravitational and fluid modes are assessed separately."}


def response_diagnostics(solved):
    report = {key: solved[key] for key in ("success", "reason", "domain", "settings")}
    if not solved["success"]:
        return report | {"valid_linear_response": False}
    settings = solved["settings"]
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 4001)
    size = perturbation_sizes(radius, solved)
    nonlinear = nonlinear_summary(radius, solved) if size["positive_density"] else {"skipped": "negative predicted density"}
    valid = size["max_density_fraction"] <= CRITERIA["max_density_fraction"] and size["max_velocity_fraction"] <= CRITERIA["max_velocity_fraction"]
    valid &= nonlinear.get("max_euler_remainder_over_axisymmetric_force", float("inf")) <= CRITERIA["max_nonlinear_force_fraction"]
    valid &= nonlinear.get("max_continuity_remainder_over_omega", float("inf")) <= CRITERIA["max_nonlinear_continuity_fraction"]
    return report | {"whole_domain": size, "selected_region": perturbation_sizes(np.linspace(2., 4.5, 1001), solved),
                     "linear_equations": linear_residuals(solved), "nonlinear_equations": nonlinear,
                     "mesh_nodes": solved["mesh_nodes"], "max_collocation_residual": solved["max_collocation_residual"],
                     "valid_linear_response": bool(valid)}


def potential_harmonic_check(potential):
    radius = np.linspace(2., 4.5, 1001)
    values = {key: CubicSpline(potential["radius_kpc"], potential[key])(radius)
              for key in ("phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc", "g0_kms2_kpc")}
    second = np.hypot(abs(values["dphi2_kms2_kpc"]), 2*abs(values["phi2_kms2"])/radius)
    fourth = np.hypot(abs(values["dphi4_kms2_kpc"]), 4*abs(values["phi4_kms2"])/radius)
    ratio = float(np.max(fourth)/max(np.max(second), 1e-20))
    return {"domain_kpc": [2., 4.5], "peak_m4_to_peak_m2_force": ratio,
            "max_m4_over_monopole_force": float(np.max(fourth/values["g0_kms2_kpc"])),
            "passes_chosen_truncation_gate": ratio <= CRITERIA["max_m4_to_m2_force"]}
