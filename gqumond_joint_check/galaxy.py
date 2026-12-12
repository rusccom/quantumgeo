"""Reuse direct Newtonian jets while evaluating the same action at new a0, ell."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.action_field import action_coefficients, flux_moments, qumond_force, weak_force
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import evaluated_jet, make_grid
from gqumond_disk_check.nuisance_likelihood import A0_UNIT


def context(saved, grid):
    data, parameters = model_data(saved["name"]), saved["parameters"]
    bank = {"data": data, "settings": grid}
    bank["radius"], bank["angular"] = make_grid(grid)
    values = [parameters[key] for key in ("inclination", "ml", "hi", "molecule")]
    jet = evaluated_jet(bank, values, direct=True)
    ratio = np.sin(np.deg2rad(parameters["inclination"])) / np.sin(np.deg2rad(data["metadata"]["inclination_deg"]))
    return bank | {"jet": jet, "parameters": parameters, "projection": np.sqrt(parameters["d"]) * ratio,
                   "baseline_cache": {}, "name": saved["name"]}


def contexts(reference, grid):
    result = []
    for saved in reference["galaxies"]:
        print("Building fixed Newtonian field: " + saved["name"], flush=True)
        result.append(context(saved, grid))
    return result


def velocity(bank, force):
    radius = np.asarray(bank["data"]["observations"]["radius_kpc"])
    sampled = CubicSpline(np.log(bank["radius"]), force)(np.log(radius))
    if not np.all(np.isfinite(sampled)) or np.any(sampled <= 0):
        raise ValueError("Nonpositive or nonfinite radial acceleration at observed radii")
    return np.sqrt(radius * sampled) * bank["projection"]


def baseline(bank, scale):
    cache = bank["baseline_cache"]
    if scale not in cache:
        force = qumond_force(bank["radius"], bank["jet"], bank["angular"], scale * A0_UNIT)
        if len(cache) > 32:
            cache.clear()
        cache[scale] = (force, velocity(bank, force))
    return cache[scale]


def curve(bank, scale, length_pc):
    force, original = baseline(bank, scale)
    if length_pc == 0:
        return original, original
    ell = length_pc / (1000 * bank["parameters"]["d"])
    _, alpha, beta = action_coefficients(bank["jet"], scale * A0_UNIT, ell)
    moments = flux_moments(bank["jet"], (alpha, ell * ell * beta), bank["angular"])
    delta = weak_force(bank["radius"], moments, bank["angular"])
    return velocity(bank, force + delta), original


def evaluate(bank, scale, length_pc):
    prediction, original = curve(bank, scale, length_pc)
    observed = bank["data"]["observations"]
    error = np.asarray(observed["error_kms"])
    residual = (prediction - observed["velocity_kms"]) / error
    return {"name": bank["name"], "data_chi2": float(residual @ residual),
            "max_velocity_change_km_s": float(np.max(np.abs(prediction - original))),
            "max_velocity_change_over_sigma": float(np.max(np.abs(prediction - original) / error)),
            "velocity_km_s": prediction.tolist(), "qumond_velocity_km_s": original.tolist()}
