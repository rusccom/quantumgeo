"""Conditional rotation-curve comparison at the same a0 and ell as the solar run."""
import numpy as np
from scipy.optimize import minimize_scalar

from gqumond_disk_check.action_field import disk_forces, qumond_force
from gqumond_disk_check.data_loader import read_profiles
from gqumond_disk_check.disk_model import at_observations, combined_jet


def model_data(name):
    data = read_profiles(name)
    data["stars"]["surface"] = data["stars"]["sigma_msun_pc2"] / data["stars"]["mass_to_light"]
    data["gas"]["surface"] = data["gas"]["sigma_msun_pc2"]
    data["star_height_kpc"] = np.sqrt(24) / np.pi * data["metadata"]["star_height_kpc"]
    data["gas_height_kpc"] = 0.2
    return data


def goodness(velocity, observations):
    residual = velocity - observations["velocity_kms"]
    return {"chi2": float(np.sum((residual / observations["error_kms"]) ** 2)),
            "rms_km_s": float(np.sqrt(np.mean(residual ** 2))),
            "point_count": len(residual)}


def predict(model, data, parameters, mass_to_light):
    forces = disk_forces(model["radius"], combined_jet(model, mass_to_light), model["angular"], parameters)
    observed = data["observations"]
    baseline = at_observations(model, forces["qumond"], observed["radius_kpc"])
    screened = at_observations(model, forces["qumond"] + forces["delta"], observed["radius_kpc"])
    return {"mass_to_light": float(mass_to_light), "qumond_km_s": baseline,
            "screened_km_s": screened, "delta_km_s": screened - baseline,
            "qumond_statistics": goodness(baseline, observed),
            "screened_statistics": goodness(screened, observed)}


def fit_objective(value, context):
    model, data, parameters, screened = context
    if screened:
        return predict(model, data, parameters, value)["screened_statistics"]["chi2"]
    force = qumond_force(model["radius"], combined_jet(model, value), model["angular"], parameters["a0"])
    velocity = at_observations(model, force, data["observations"]["radius_kpc"])
    return goodness(velocity, data["observations"])["chi2"]


def fit_mass_to_light(model, data, parameters):
    fits = [minimize_scalar(fit_objective, args=((model, data, parameters, screen),),
                           bounds=(0.1, 1.0), method="bounded", options={"xatol": 0.00005})
            for screen in (False, True)]
    result = predict(model, data, parameters, fits[1].x)
    return result | {"qumond_optimum_ml": float(fits[0].x),
                     "optimizer_success": all(bool(fit.success) for fit in fits),
                     "objective_calls": sum(int(fit.nfev) for fit in fits),
                     "fitting_convention": "Separate QUMOND and screened M/L fits; same fixed a0, ell, D, i, gas and geometry; M/L bounds [0.1,1.0]"}
