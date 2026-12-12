"""Descriptive field, ring and parameter diagnostics without pixel p-values."""
import numpy as np

from ngc2403_forward_check.control import sample_weights
from ngc2403_forward_check.diagnostics import ring_values


def velocity_metrics(context, velocity):
    residual = velocity - context["observed"]
    observed = ring_values(context, context["observed"])
    modeled = ring_values(context, velocity)
    rings = [{"ring_index": index, "radius_nominal_kpc": observed[index]["radius_kpc"],
              "model_minus_observed_c1_kms": modeled[index]["c1_kms"] - observed[index]["c1_kms"]}
             for index in observed]
    return {"weighted_los_rms_kms": float(np.sqrt(np.average(residual**2, weights=sample_weights(context)))),
            "median_abs_los_residual_kms": float(np.median(np.abs(residual))), "rings": rings,
            "max_abs_ring_c1_residual_kms": max(abs(row["model_minus_observed_c1_kms"]) for row in rings)}


def spectral_metrics(context, predicted):
    difference = predicted["gaussian"] - predicted["centroid"]
    return velocity_metrics(context, predicted["gaussian"]) | {
        "max_gaussian_minus_centroid_kms": float(np.max(np.abs(difference))),
        "rms_gaussian_minus_centroid_kms": float(np.sqrt(np.mean(difference**2))),
        "fitted_width_quantiles_kms": np.quantile(predicted["fitted_width"], [.05, .5, .95])}


def parameter_metrics(context, spec, solution):
    if not spec["modes"]:
        return {}
    sine = np.sin(np.deg2rad(context["theory"]["inclination_deg"]))
    values = np.asarray(solution["coefficients_los_kms"]).reshape(len(spec["modes"]), -1) / sine
    return {mode: {"min_kms": float(row.min()), "max_kms": float(row.max())}
            for mode, row in zip(spec["modes"], values)}


def degeneracy_diagnostic(context, problem):
    stamps = problem["stamps"]
    theta, radius = stamps["theta"], stamps["radius"]
    sine = np.sin(np.deg2rad(context["theory"]["inclination_deg"]))
    delta = np.interp(radius, problem["knots"], np.linspace(-5., 5., len(problem["knots"])))
    circular_change = sine * delta * np.cos(theta)
    flow_change = -sine * delta * (np.cos(2 * theta) * np.cos(theta) + np.sin(2 * theta) * np.sin(theta))
    residual = circular_change + flow_change
    return {"identity": "DiskFit phase0: Vt->Vt+f, V2t->V2t+f, V2r->V2r+f leaves the full LOS field unchanged",
            "deprojected_f_range_kms": [-5., 5.],
            "max_abs_field_difference_kms": float(np.max(np.abs(residual))),
            "max_abs_beam_centroid_difference_kms": float(np.max(np.abs(np.sum(stamps["weight"] * residual, axis=1)))),
            "consequence": "The same brightness and line width then give identical beam/channel spectra and extracted peaks; this is a structural degeneracy, not an optimizer defect."}
