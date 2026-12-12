"""Signed velocity biases and actual width/wing checks without a fabricated likelihood."""
import numpy as np

from ngc2403_forward_check.control import sample_weights
from ngc2403_forward_check.diagnostics import ring_values


def aligned_profiles(context, predicted):
    axis = context["axis"]
    shift = predicted["gaussian"] - context["observed"]
    order = np.argsort(axis)
    return np.array([np.interp(axis + delta, axis[order], row[order], left=0, right=0)
                     for row, delta in zip(predicted["profiles"], shift)])


def width_summary(context, predicted):
    difference = predicted["fitted_width"] - context["observed_width"]
    return {"observed_width_quantiles_kms": np.quantile(context["observed_width"], [.1, .5, .9]).tolist(),
            "model_width_quantiles_kms": np.quantile(predicted["fitted_width"], [.1, .5, .9]).tolist(),
            "width_difference_quantiles_kms": np.quantile(difference, [.1, .5, .9]).tolist(),
            "width_absolute_difference_median_kms": float(np.median(np.abs(difference)))}


def wing_masks(context):
    axis, peak = context["axis"], context["observed"]
    direction = np.sign(context["theory"]["systemic_kms"] - peak)
    offset = (axis[None, :] - peak[:, None]) * direction[:, None]
    valid = (np.abs(peak - context["theory"]["systemic_kms"]) > 30)
    valid &= (peak > axis.min() + 60) & (peak < axis.max() - 60)
    return {"toward": (offset > 20) & (offset <= 60), "away": (offset < -20) & (offset >= -60),
            "core": np.abs(offset) <= 20, "valid": valid}


def wing_ratios(context, profiles):
    masks = wing_masks(context)
    spacing = np.abs(np.gradient(context["axis"]))
    core = np.sum(profiles * masks["core"] * spacing, axis=1)
    ratios = {key: np.sum(profiles * masks[key] * spacing, axis=1) / core for key in ("toward", "away")}
    return {key: values[masks["valid"]] for key, values in ratios.items()}


def wing_summary(context, profiles):
    observed = wing_ratios(context, context["observed_profiles"])
    raw = wing_ratios(context, context["observed_profiles"] + context["observed_background_noise_units"][:, None])
    model = wing_ratios(context, profiles)
    asymmetry = observed["toward"] - observed["away"]
    difference = model["toward"] - model["away"] - asymmetry
    return {"wing_sample_count": len(asymmetry), "wing_definition": "Signed20-60 km/s wing area / +/-20 km/s core; positive direction is toward systemic; no noise clipping",
            "observed_toward_minus_away_median": float(np.median(asymmetry)),
            "model_toward_minus_away_median": float(np.median(model["toward"] - model["away"])),
            "wing_asymmetry_absolute_difference_median": float(np.median(np.abs(difference))),
            "observed_wing_medians": {key: float(np.median(value)) for key, value in observed.items()},
            "observed_wing_medians_before_fitted_background": {key: float(np.median(value)) for key, value in raw.items()},
            "observed_asymmetry_before_fitted_background": float(np.median(raw["toward"] - raw["away"])),
            "model_wing_medians": {key: float(np.median(value)) for key, value in model.items()}}


def shape_summary(context, predicted):
    aligned = aligned_profiles(context, predicted)
    mask = np.abs(context["axis"][None, :] - context["observed"][:, None]) <= 60
    residual = aligned - context["observed_profiles"]
    raw_offset = -np.sum(np.where(mask, residual, 0), axis=1) / mask.sum(axis=1)
    background = context["observed_background_noise_units"]
    offset = np.clip(raw_offset, -3 - background, 3 - background)
    residual += offset[:, None]
    rms = np.sqrt(np.sum(np.where(mask, residual ** 2, 0), axis=1) / mask.sum(axis=1))
    result = {"aligned_profile_rms_noise_quantiles": np.quantile(rms, [.1, .5, .9]).tolist(),
              "aligned_profile_rms_noise_median": float(np.median(rms)),
              "profile_background_delta_quantiles_noise": np.quantile(offset, [.1, .5, .9]).tolist(),
              "profile_background_bound_fraction": float(np.mean(offset != raw_offset))}
    return result | width_summary(context, predicted) | wing_summary(context, aligned)


def ring_summary(context, predicted, midplane):
    model = ring_values(context, predicted["gaussian"])
    cold, observed = ring_values(context, midplane), ring_values(context, context["observed"])
    rows = [{"ring_index": key, "radius_nominal_kpc": row["radius_kpc"],
             "model_c1_kms": row["c1_kms"], "midplane_c1_kms": cold[key]["c1_kms"],
             "observed_c1_kms": observed[key]["c1_kms"],
             "peak_minus_midplane_c1_kms": row["c1_kms"] - cold[key]["c1_kms"],
             "model_minus_observed_c1_kms": row["c1_kms"] - observed[key]["c1_kms"]}
            for key, row in model.items()]
    return {"rings": rows, "max_abs_ring_bias_kms": max(abs(row["peak_minus_midplane_c1_kms"]) for row in rows),
            "ring_bias_range_kms": [min(row["peak_minus_midplane_c1_kms"] for row in rows), max(row["peak_minus_midplane_c1_kms"] for row in rows)]}


def summarize(context, predicted, midplane):
    bias = predicted["gaussian"] - midplane
    residual = predicted["gaussian"] - context["observed"]
    projection = midplane - context["theory"]["systemic_kms"]
    sign = np.sign(projection)
    major = np.abs(projection) > 60
    result = {"median_signed_tangential_los_bias_kms": float(np.median(bias[major] * sign[major])),
              "max_abs_sample_los_bias_kms": float(np.max(np.abs(bias))),
              "los_residual_rms_kms": float(np.sqrt(np.average(residual ** 2, weights=sample_weights(context)))),
              "major_selection": "abs(midplaneLOS-vsys)>60km/s; signed negative means toward systemic"}
    return result | ring_summary(context, predicted, midplane) | shape_summary(context, predicted)


def compare(first, second):
    difference = second["gaussian"] - first["gaussian"]
    return {"max_peak_difference_kms": float(np.max(np.abs(difference))),
            "median_peak_difference_kms": float(np.median(difference)),
            "max_fitted_width_difference_kms": float(np.max(np.abs(second["fitted_width"] - first["fitted_width"])))}
