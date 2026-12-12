"""Bounded linear fits for a supplied common bisymmetric phase."""
import numpy as np
from scipy.optimize import lsq_linear

from ngc2403_bisymmetric_check.model import baseline_velocity, circular_design, flow_design, harmonic_profiles


def matrix_record(matrix, weight):
    values = np.linalg.svd(matrix * np.sqrt(weight[:, None]), compute_uv=False)
    tolerance = values[0] * max(matrix.shape) * np.finfo(float).eps
    rank = int(np.sum(values > tolerance))
    return {"rank": rank, "columns": matrix.shape[1], "full_rank": rank == matrix.shape[1],
            "singular_values": values, "smallest_over_largest": float(values[-1] / values[0]),
            "condition_number": float(values[0] / values[-1]) if rank == matrix.shape[1] else None}


def fit_linear(matrix, target, context, options):
    mask = options.get("mask", np.ones(len(target), dtype=bool))
    weight = np.sqrt(context["weight"][mask])
    bounds = options["bounds"]
    fitted = lsq_linear(matrix[mask] * weight[:, None], target[mask] * weight,
                        bounds=bounds, method="bvls", tol=1e-10, max_iter=100)
    return {"coefficients_kms": fitted.x, "success": bool(fitted.success),
            "optimality": float(fitted.optimality), "active_bounds": fitted.active_mask,
            "prediction": matrix @ fitted.x}


def residual_metrics(prediction, context, mask=None):
    mask = np.ones(len(prediction), dtype=bool) if mask is None else mask
    residual = prediction[mask] - context["observed"][mask]
    weight = context["weight"][mask]
    return {"weighted_rss": float(np.sum(weight * residual**2)),
            "weighted_rms_kms": float(np.sqrt(np.average(residual**2, weights=weight))),
            "sample_count": int(mask.sum())}


def fit_phase(context, operator, phase, options):
    spatial, knots = operator
    matrix = flow_design(spatial, knots, context["sin_i"], phase)
    baseline = baseline_velocity(spatial, context)
    fitted = fit_linear(matrix, context["observed"] - baseline, context,
                         options | {"bounds": (-options["cap"], options["cap"])})
    prediction = baseline + fitted.pop("prediction")
    return fitted | {"phase_deg": float(phase), "cap_kms": options["cap"], "radial_knots": knots,
                      "prediction": prediction, "metrics": residual_metrics(prediction, context, options.get("mask")),
                      "fixed_gravity_design": matrix_record(matrix, context["weight"])}


def free_circular(context, operator, mask=None):
    spatial, knots = operator
    matrix = circular_design(spatial, knots, context["sin_i"])
    fitted = fit_linear(matrix, context["observed"] - context["theory"]["systemic_kms"], context,
                         {"bounds": (20., 200.), "mask": np.ones(len(matrix), bool) if mask is None else mask})
    prediction = fitted.pop("prediction") + context["theory"]["systemic_kms"]
    return fitted | {"prediction": prediction, "metrics": residual_metrics(prediction, context, mask),
                      "radial_knots": knots, "design": matrix_record(matrix, context["weight"])}


def augmented_rank(context, operator, phase):
    spatial, knots = operator
    circular = circular_design(spatial, knots, context["sin_i"])
    flow = flow_design(spatial, knots, context["sin_i"], phase)
    return matrix_record(np.column_stack([circular, flow]), context["weight"])


def amplitude_record(solution, context):
    radius = np.linspace(solution["radial_knots"][3], solution["radial_knots"][-4], 501)
    profiles = harmonic_profiles(radius, solution, context)
    maximum = np.maximum(np.abs(profiles["V2t_kms"]), np.abs(profiles["V2r_kms"]))
    return {"max_abs_profile_kms": float(maximum.max()),
            "max_fraction_of_fixed_circular_speed": float(np.max(maximum / profiles["Vt_fixed_kms"])),
            "max_abs_c1_correction_kms": float(np.max(np.abs(profiles["c1_kms"] - profiles["Vt_fixed_kms"]))),
            "max_abs_c3_kms": float(np.max(np.abs(profiles["c3_kms"])))}
