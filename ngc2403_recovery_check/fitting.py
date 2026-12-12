"""Conditional generalized least-squares recovery from all synthetic channels."""
import numpy as np
from scipy.optimize import least_squares

from ngc2403_noise_check import whiten
from ngc2403_recovery_check.forward import initialize_from_data, render
from ngc2403_recovery_check.model import monopole_speed


def residual(parameters, data, operator, noise):
    return whiten(render(parameters, operator) - data, noise).ravel()


def fit_cube(data, operator, noise):
    start = initialize_from_data(data, operator)
    lower = [-20., np.log(.5), np.log(.2), 5., np.log(6.), 110.]
    upper = [20., np.log(10.), np.log(5.), 80., np.log(25.), 150.]
    result = least_squares(residual, start, args=(data, operator, noise), bounds=(lower, upper),
                           x_scale="jac", max_nfev=80, ftol=1e-9, xtol=1e-9, gtol=1e-6)
    singular = np.linalg.svd(result.jac, compute_uv=False)
    rank = int(np.linalg.matrix_rank(result.jac))
    if not result.success or rank != 6 or np.any(result.active_mask):
        raise ValueError("Conditional recovery failed convergence, rank or bounds: " + result.message)
    covariance = np.linalg.inv(result.jac.T @ result.jac)
    return {"parameters": result.x, "conditional_covariance": covariance, "rank": rank,
            "condition": float(singular[0] / singular[-1]), "success": bool(result.success),
            "evaluations": int(result.nfev), "optimality": float(result.optimality),
            "whitened_rss": float(np.sum(result.fun**2)), "rss_per_nominal_dof": float(np.sum(result.fun**2) / (data.size - 6))}, result.jac


def speed_uncertainty(fit, inclination):
    parameters = np.asarray(fit["parameters"])
    steps = 1e-5 * np.maximum(np.abs(parameters), 1.)
    perturbations = np.diag(steps)
    gradient = np.array([(monopole_speed(parameters + delta, inclination) - monopole_speed(parameters - delta, inclination)) / (2 * step)
                         for delta, step in zip(perturbations, steps)])
    variance = gradient @ np.asarray(fit["conditional_covariance"]) @ gradient
    return float(np.sqrt(max(variance, 0.)))
