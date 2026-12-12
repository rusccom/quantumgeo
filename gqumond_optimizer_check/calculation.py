"""Original residual function, finite-step slices and bounded local continuation."""
import time

import numpy as np
from scipy.optimize import least_squares

from gqumond_disk_check.nuisance_likelihood import residuals
from gqumond_disk_check.nuisance_optimizer import full_values, objective
from gqumond_disk_check.nuisance_run import evaluated_result
from gqumond_optimizer_check.inputs import ACTIVE, LABELS, local_bounds


def objective_record(values, banks, options=None):
    residual = residuals(values, banks, options or {})
    data, prior = residual[:-12], residual[-12:]
    return {"objective": float(residual @ residual), "data_chi2": float(data @ data),
            "prior_chi2": float(prior @ prior)}


def coordinate_slices(initial, banks, steps):
    baseline = objective_record(initial, banks)
    rows = []
    for index, label in zip(ACTIVE, LABELS):
        for step in steps:
            rows.extend(slice_pair(initial, banks, (index, label, step), baseline))
    return {"baseline": baseline, "rows": rows}


def slice_pair(initial, banks, specification, baseline):
    index, label, step = specification
    rows = []
    for sign in (-1, 1):
        values = initial.copy()
        values[index] += sign * step
        result = objective_record(values, banks)
        rows.append({"coordinate": label, "index": int(index), "step": sign * step,
                     **result, "objective_change": result["objective"] - baseline["objective"]})
    derivative = (rows[1]["objective"] - rows[0]["objective"]) / (2 * step)
    return [row | {"central_difference_derivative": derivative} for row in rows]


def refine(initial, banks, bounds, budget):
    context = {"initial": initial.copy(), "active": ACTIVE, "banks": banks, "options": {}}
    started = time.perf_counter()
    fit = least_squares(objective, initial[ACTIVE], args=(context,), bounds=bounds,
                        x_scale="jac", diff_step=1e-4, ftol=1e-9, xtol=1e-9, gtol=1e-5,
                        max_nfev=budget)
    values = full_values(fit.x, context)
    return {"values": values, **objective_record(values, banks),
            "success": bool(fit.success), "status": int(fit.status), "message": fit.message,
            "optimality": float(fit.optimality), "active_bounds": fit.active_mask,
            "nfev": int(fit.nfev), "njev": int(fit.njev), "budget_nfev": budget,
            "elapsed_seconds": time.perf_counter() - started}


def exact_record(values, banks, label):
    source = {"values": values, "diagnostic_label": label}
    result = evaluated_result(source, banks, {"screened": True, "direct": True})
    result["objective"] = result["data_chi2"] + result["prior_chi2"]
    return result


def verify_candidates(reference, coarse, nominal, banks):
    choices = {"original": reference["values"], "coarse_candidate": coarse["values"],
               "nominal_candidate": nominal["values"]}
    results = {label: exact_record(np.asarray(values), banks, label) for label, values in choices.items()}
    best = min(results, key=lambda label: results[label]["objective"])
    return {"candidates": results, "best_direct_label": best,
            "direct_improvement": results["original"]["objective"] - results[best]["objective"]}
