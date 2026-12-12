"""Bounded weighted least squares with visible rank and bound diagnostics."""
import numpy as np
from scipy.optimize import lsq_linear


def fit_arrays(context, problem, spec):
    count = len(problem["knots"])
    sine = np.sin(np.deg2rad(context["theory"]["inclination_deg"]))
    design = np.column_stack([problem["design"][mode] for mode in spec["modes"]])
    lower = np.concatenate([np.full(count, 0. if mode == "c1" else -spec["bound"] * sine)
                            for mode in spec["modes"]])
    upper = np.concatenate([np.full(count, 400. if mode == "c1" else spec["bound"] * sine)
                            for mode in spec["modes"]])
    base = problem["fixed"] if spec["fixed"] else context["theory"]["systemic_kms"]
    return design, (lower, upper), context["observed"] - base


def solve(context, problem, spec, train, correction=None):
    if not spec["modes"]:
        return {"coefficients_los_kms": [], "knots": problem["knots"], "rank": 0,
                "parameters": 0, "condition": None, "success": True, "active_bounds": 0}
    design, bounds, target = fit_arrays(context, problem, spec)
    target = target if correction is None else target - correction
    weight = np.sqrt(problem["weight"][train])
    matrix = design[train] * weight[:, None]
    result = lsq_linear(matrix, target[train] * weight, bounds=bounds, method="bvls", tol=1e-10)
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(matrix))
    if not result.success:
        raise ValueError("Bounded kinematic fit did not converge: " + result.message)
    return {"coefficients_los_kms": result.x, "knots": problem["knots"], "rank": rank,
            "parameters": matrix.shape[1], "condition": float(singular[0] / singular[-1]),
            "success": bool(result.success), "active_bounds": int(np.count_nonzero(result.active_mask)),
            "optimality": float(result.optimality), "status": int(result.status)}


def centroid_prediction(context, problem, spec, solution):
    base = problem["fixed"] if spec["fixed"] else np.full(len(context["observed"]), context["theory"]["systemic_kms"])
    if not spec["modes"]:
        return base
    design = np.column_stack([problem["design"][mode] for mode in spec["modes"]])
    return base + design @ np.asarray(solution["coefficients_los_kms"])
