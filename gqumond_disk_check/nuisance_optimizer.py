"""Penalized fits with distinct data residuals and standardized prior pulls."""
import numpy as np
from scipy.optimize import least_squares

from gqumond_disk_check.nuisance_likelihood import SOURCE, residuals


def search_bounds(banks, options=None):
    lower, upper = [0.3], [3.0]
    for bank in banks:
        source = SOURCE["galaxies"][bank["data"]["metadata"]["name"]]
        fractional = source["distance_sigma_mpc"] / source["distance_mpc"]
        bounds = (bank["angles"] - source["inclination_deg"]) / source["inclination_sigma_deg"]
        lower.extend([-10, -0.8 / fractional, bounds[0], -10])
        upper.extend([10, 1 / fractional, bounds[-1], 10])
    lower, upper = np.array(lower), np.array(upper)
    if (options or {}).get("pull_bound") is not None:
        limit = options["pull_bound"]
        lower[1:], upper[1:] = np.maximum(lower[1:], -limit), np.minimum(upper[1:], limit)
    return lower, upper


def jacobian_pattern(banks):
    counts = [len(bank["data"]["observations"]["radius_kpc"]) for bank in banks]
    pattern = np.zeros((sum(counts) + 12, 13), dtype=int)
    offset = 0
    for index, count in enumerate(counts):
        pattern[offset:offset + count, 0] = 1
        pattern[offset:offset + count, 1 + 4 * index:5 + 4 * index] = 1
        offset += count
    pattern[offset:, 1:] = np.eye(12, dtype=int)
    return pattern


def full_values(partial, context):
    values = context["initial"].copy()
    values[context["active"]] = partial
    return values


def objective(partial, context):
    return residuals(full_values(partial, context), context["banks"], context["options"])


def optimize(banks, initial, options, active=None):
    active = np.arange(13) if active is None else np.asarray(active)
    context = {"banks": banks, "initial": np.asarray(initial).copy(), "active": active, "options": options}
    lower, upper = search_bounds(banks, options)
    fit = least_squares(objective, context["initial"][active], args=(context,),
                        bounds=(lower[active], upper[active]), x_scale="jac", diff_step=1e-4,
                        jac_sparsity=jacobian_pattern(banks)[:, active], ftol=2e-7,
                        xtol=2e-6, gtol=1e-4, max_nfev=100)
    result = {"values": full_values(fit.x, context), "success": bool(fit.success),
              "objective": float(2 * fit.cost), "nfev": int(fit.nfev),
              "optimality": float(fit.optimality), "active_bounds": fit.active_mask,
              "message": fit.message, "active_parameters": active, "options": options}
    print({key: result[key].tolist() if isinstance(result[key], np.ndarray) else result[key]
           for key in ("success", "objective", "nfev", "values")}, flush=True)
    return result
