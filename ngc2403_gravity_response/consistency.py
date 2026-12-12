"""Analytic weak-kernel calibrations and agreement with the existing m=0 solver."""
import numpy as np

from gqumond_disk_check.action_field import disk_forces
from gqumond_disk_check.multipoles import angular_grid
from ngc2403_gravity_response.harmonics import angular_basis
from ngc2403_gravity_response.newtonian import harmonic_jet
from ngc2403_gravity_response.solver import prepare_background, solve_response
from ngc2403_gravity_response.weak import flux_moments, weak_solution


def analytic_chi(radius, angular):
    factor = np.exp(-radius*radius)/3*(1+.3j)
    values = {key: np.zeros((len(radius), len(angular["degree"])), complex) for key in ("potential", "first", "second")}
    values["potential"][:, 0] = radius*radius*factor
    values["first"][:, 0] = (2*radius-2*radius**3)*factor
    values["second"][:, 0] = (2-10*radius*radius+4*radius**4)*factor
    return values, factor


def analytic_cases(radius, angular):
    values, factor = analytic_chi(radius, angular)
    jet = harmonic_jet(radius, values, angular)
    zero = np.zeros_like(jet["r"])
    vector = {key: jet[key] for key in ("r", "theta", "phi")}
    tensor = {key: zero.copy() for key in ("rr", "rtheta", "rphi", "thetatheta", "thetaphi", "phiphi")}
    absent = {key: zero.copy() for key in vector}
    signal, derivative = radius*radius*factor*3, (2*radius-2*radius**3)*factor*3
    isotropic = tensor | {key: values["potential"]@angular["P"] for key in ("rr", "thetatheta", "phiphi")}
    return [("gradient", vector, tensor, signal, derivative), ("isotropic", absent, isotropic, -signal, -derivative),
            ("hessian", absent, {key: jet[key] for key in tensor},
             (14*radius**2-4*radius**4)*factor*3, (28*radius-44*radius**3+8*radius**5)*factor*3)]


def analytic_checks():
    radius, angular = np.geomspace(1e-5, 40, 1001), angular_basis(2, 40, 64)
    selected = (radius > .1) & (radius < 4)
    output = []
    for name, vector, tensor, potential, force in analytic_cases(radius, angular):
        result = weak_solution(radius, flux_moments(vector, tensor, angular), angular)
        p_error = float(np.max(np.abs(result["potential"][selected]-potential[selected]))/np.max(np.abs(potential[selected])))
        f_error = float(np.max(np.abs(result["first"][selected]-force[selected]))/np.max(np.abs(force[selected])))
        output.append({"case": name, "relative_to_peak_potential_error": p_error, "relative_to_peak_force_error": f_error,
                       "within_target": max(p_error, f_error) < 1e-5})
    return {"chi": "(1+0.3i) R^2 exp(-r^2) exp(2i phi); regular complex m2 mode", "results": output}


def axisymmetric_check(source):
    changed = source | {key: np.zeros_like(source["radius_kpc"], complex) for key in ("star_surface2_msun_pc2", "gas_surface2_msun_pc2")}
    settings = {"radial_count": 601, "angular_count": 64, "max_degree": 48, "azimuth_count": 12, "ell_kpc": .19}
    prepared = prepare_background(changed, settings)
    result = solve_response(prepared)
    rename = {"p_r": "r", "p_theta": "theta", "H_rr": "rr", "H_rtheta": "rtheta", "H_thetatheta": "thetatheta", "H_phiphi": "phiphi"}
    jet = {key: prepared["background_jet"][value].real for key, value in rename.items()}
    reference = disk_forces(prepared["radius_kpc"], jet, angular_grid(48, 64), {"a0": prepared["options"]["a0_kms2_kpc"], "ell": .19})
    force = reference["qumond"]+reference["delta"]
    selected = (result["radius_kpc"] > .5) & (result["radius_kpc"] < 12)
    error = float(np.max(np.abs((result["g0_kms2_kpc"][selected]-force[selected])/force[selected])))
    leakage = float(np.max(np.abs(result["phi2_kms2"][selected])))
    return {"relative_force_error": error, "zero_m2_leakage_kms2": leakage, "within_target": error < 1e-10 and leakage < 1e-7}
