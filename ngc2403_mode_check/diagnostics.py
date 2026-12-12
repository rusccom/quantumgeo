"""Ritz residuals and restricted singular values with explicit one-sided bounds."""
from time import perf_counter
import numpy as np

from ngc2403_mode_check.operator_modes import feedback_action, field_counters, physical_mode


def projected_operator(state):
    count = state["completed"]
    basis, images = state["basis"][:, :count], state["images"][:, :count]
    return basis, images, basis.conj().T @ images


def complex_record(value):
    return {"real": float(np.real(value)), "imaginary": float(np.imag(value))}


def checked_ritz(pair, data, context):
    value, coefficients = pair
    basis, images, _ = data
    vector = basis @ coefficients
    norm = np.linalg.norm(vector)
    vector, coefficients = vector/norm, coefficients/norm
    direct = feedback_action(vector, context)
    residual = float(np.linalg.norm(direct-value*vector))
    estimated = float(np.linalg.norm(images@coefficients-value*vector))
    scale = max(np.linalg.norm(direct), abs(value), 1e-30)
    record = {"eigenvalue_K": complex_record(value), "distance_to_one": float(abs(1-value)),
              "direct_absolute_residual": residual, "direct_relative_residual": float(residual/scale),
              "stored_action_residual": estimated, "direct_superposition_error": float(np.linalg.norm(direct-images@coefficients)),
              "passes_residual_tolerance": bool(residual/scale <= context["options"]["ritz_tolerance"])}
    return record, physical_mode(vector, context)


def verify_ritz(data, context):
    values, vectors = np.linalg.eig(data[2])
    selected = np.argsort(abs(values-1))[:context["options"]["verify_modes"]]
    checked = [checked_ritz((values[index], vectors[:, index]), data, context) for index in selected]
    return [item[0] for item in checked], np.column_stack([item[1] for item in checked]), values


def restricted_singular(data, context):
    basis, images, _ = data
    _, singular, adjoint = np.linalg.svd(basis-images, full_matrices=False)
    vector = basis @ adjoint[-1].conj()
    vector /= np.linalg.norm(vector)
    direct = vector-feedback_action(vector, context)
    norm = float(np.linalg.norm(direct))
    report = {"restricted_sigma_min": float(singular[-1]), "direct_residual_norm": norm,
              "inverse_norm_lower_bound_if_invertible": None if norm == 0 else 1/norm,
              "bound_direction": "sigma_min(A) <= restricted minimum; ||A^-1|| >= 1/||A v|| for unit v, if invertible.",
              "scope": "A=I-K in the stated weighted norm. Neither a certified global minimum nor a full condition number."}
    return report, physical_mode(vector, context)


def forced_projection(data, context):
    basis, images, _ = data
    forcing = context["forcing"]
    coefficients = np.linalg.lstsq(basis-images, forcing, rcond=None)[0]
    candidate = basis @ coefficients
    direct = candidate-feedback_action(candidate, context)
    scale = np.linalg.norm(forcing)
    return {"weighted_response_over_forcing": float(np.linalg.norm(candidate)/scale),
            "direct_relative_equation_residual": float(np.linalg.norm(direct-forcing)/scale),
            "scope": "Forced least-squares solution restricted to this Krylov subspace; not a replacement physical model."}


def projected_pole(data, context):
    basis, _, operator = data
    values, right = np.linalg.eig(operator)
    index = np.argmin(abs(values-1))
    value, vector = values[index], right[:, index]
    left_values, left = np.linalg.eig(operator.conj().T)
    dual = left[:, np.argmin(abs(left_values-value.conjugate()))]
    overlap = np.vdot(dual, vector)
    if abs(overlap) < 1e-12 or abs(1-value) < 1e-14:
        return {"available": False, "reason": "Nearly defective or singular projected eigenpair"}
    dual /= np.conj(overlap)
    forcing = basis.conj().T @ context["forcing"]
    excitation = abs(np.vdot(dual, forcing))/np.linalg.norm(forcing)
    return {"available": True, "projected_eigenvalue_condition": float(np.linalg.norm(dual)*np.linalg.norm(vector)),
            "left_forcing_coupling_fraction": float(excitation), "pole_response_gain": float(excitation/abs(1-value)),
            "scope": "Nearest projected simple eigenpair with left-right pairing=1; not a full-operator modal completeness claim."}


def geometry_report(result, data):
    context, state = result["context"], result["arnoldi"]
    basis, _, projected = data
    denominator = max(np.linalg.norm(projected)**2, 1e-30)
    commutator = projected.conj().T@projected-projected@projected.conj().T
    return {"completed_steps": state["completed"], "breakdown": state["breakdown"],
            "basis_orthogonality_error": float(np.linalg.norm(basis.conj().T@basis-np.eye(state["completed"]), ord=2)),
            "projected_nonnormality": float(np.linalg.norm(commutator)/denominator),
            "weighted_norm": "sum_i normalized(R_i SigmaHI0_i deltaR_i) |S_i|^2; endpoints S=0.",
            "settings": context["work"]["settings"], "gravity_settings": context["work"]["prepared"]["options"],
            "source_sha256": context["work"]["source"].get("source_sha256"),
            "options": context["options"], "projected_nearest_pole": projected_pole(data, context)}


def mode_report(result):
    context = result["context"]
    data = projected_operator(result["arnoldi"])
    modes, shapes, values = verify_ritz(data, context)
    singular, singular_shape = restricted_singular(data, context)
    forced = forced_projection(data, context)
    report = geometry_report(result, data) | {"ritz_modes_nearest_one": modes,
              "restricted_singular_diagnostic": singular, "forced_response": forced,
              "runtime_seconds_after_preparation": perf_counter()-context["started"],
              "field_counters": field_counters(context), "temporal_stability_assessed": False,
              "ritz_interpretation": "A direct residual verifies an approximate eigenvector; for a nonnormal operator it is not an eigenvalue-error bound.",
              "scope": "Spatial self-consistency at fixed real pattern speed and finite-annulus BC. Missing Ritz modes are not excluded; no time evolution, outgoing-wave boundary or growth rate is inferred."}
    arrays = {"radius_kpc": context["work"]["source"]["radius_kpc"], "ritz_density_modes": shapes,
              "singular_density_direction": singular_shape, "projected_eigenvalues": values}
    return report, arrays
