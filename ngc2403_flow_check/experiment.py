"""Exact beam/channel evaluation of centroid-trained kinematic hypotheses."""
import numpy as np

from ngc2403_forward_check.spectra import extract_models, projected_spectra
from ngc2403_flow_check.basis import line_field
from ngc2403_flow_check.diagnostics import parameter_metrics, spectral_metrics, velocity_metrics
from ngc2403_flow_check.fitting import centroid_prediction, solve
from ngc2403_flow_check.validation import heldout_field


def evaluate_field(context, stamps, centers):
    profiles, centroid = projected_spectra(context, centers, stamps["weight"], {"width_kms": 10.})
    return extract_models(context, profiles) | {"centroid": centroid, "profiles": profiles}


def in_sample(context, problem, spec):
    train = np.ones(len(context["observed"]), dtype=bool)
    solution = solve(context, problem, spec, train)
    centers = line_field(context, problem["stamps"], spec, solution)
    predicted = evaluate_field(context, problem["stamps"], centers)
    result = {"solution": solution, "specification": spec,
              "deprojected_harmonic_amplitudes": parameter_metrics(context, spec, solution),
              "centroid": velocity_metrics(context, predicted["centroid"]),
              "gaussian": spectral_metrics(context, predicted)}
    return result, predicted["gaussian"]


def cross_validate(context, problem, spec, offset):
    centers, records, fold_index = heldout_field(context, problem, spec, offset)
    predicted = evaluate_field(context, problem["stamps"], centers)
    weight = problem["weight"]
    for record in records:
        keep = fold_index == record["fold"]
        error = predicted["gaussian"][keep] - context["observed"][keep]
        record["heldout_weighted_los_rms_kms"] = float(np.sqrt(np.average(error**2, weights=weight[keep])))
    return {"folds": records, "centroid": velocity_metrics(context, predicted["centroid"]),
            "gaussian": spectral_metrics(context, predicted)}, predicted["gaussian"]


def bound_sensitivity(context, problem, specs):
    output = {}
    train = np.ones(len(context["observed"]), dtype=bool)
    for name in ("fixed_harmonic", "harmonic_control"):
        records = []
        for bound in (5., 10., 20.):
            spec = specs[name] | {"bound": bound}
            solution = solve(context, problem, spec, train)
            velocity = centroid_prediction(context, problem, spec, solution)
            records.append({"bound_deprojected_kms": bound, "solution": solution,
                            "centroid": velocity_metrics(context, velocity)})
        output[name] = records
    return output
