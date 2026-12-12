"""Sector-balanced ring diagnostics; objective values are not statistical chi2.

Tilted fits assume circular flow and have an explicit PA/s1 ambiguity. Beam-
correlated pixels and azimuthal sectors are not treated as independent data.
"""
import numpy as np
from scipy.optimize import least_squares
from gqumond_kinematics_check.ring_geometry import disk_coordinates, sector_means, sector_weights


def harmonic_design(theta, inclination, order=3):
    columns = [function(number * theta) for number in range(1, order + 1)
               for function in (np.cos, np.sin)]
    return np.sin(np.deg2rad(inclination)) * np.array(columns).T


def linear_fit(design, context, mask=None):
    mask = np.ones(len(design), dtype=bool) if mask is None else np.asarray(mask)
    weight = np.sqrt(context["weight"][mask])
    matrix = design[mask] * weight[:, None]
    target = context["target"][mask] * weight
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    condition = float(singular[0] / singular[-1]) if len(singular) and singular[-1] > 0 else None
    return {"coefficients": coefficients, "prediction": design @ coefficients,
            "rank": int(rank), "condition_number": condition}


def fit_record(fit, context, names):
    residual = context["target"] - fit["prediction"]
    weight = context["weight"]
    return {"coefficients_kms": dict(zip(names, fit["coefficients"].tolist())),
            "sector_balanced_residual_rms_kms": float(np.sqrt(np.sum(weight * residual**2) / np.sum(weight))),
            "pixel_residual_median_kms": float(np.median(residual)),
            "pixel_residual_mad_kms": float(np.median(np.abs(residual - np.median(residual)))),
            "sector_residual_mean_kms": [float(value) if np.isfinite(value) else None
                                         for value in sector_means(residual, context)],
            "rank": fit["rank"], "condition_number": fit["condition_number"]}


def circular_design(angles, context):
    geometry = context["geometry"] | {"inclination_deg": angles[0], "pa_deg": angles[1]}
    theta = disk_coordinates(context, geometry)["theta"]
    return (np.sin(np.deg2rad(angles[0])) * np.cos(theta))[:, None]


def tilt_residual(angles, context):
    fit = linear_fit(circular_design(angles, context), context)
    return (fit["prediction"] - context["target"]) * np.sqrt(context["weight"])


def tilt_solution(context, settings):
    geometry = context["geometry"]
    bounds = settings.get("inclination_bounds", (15., 87.))
    pa = geometry["pa_deg"]
    pa_span = settings.get("pa_half_width_deg", 30.)
    lower, upper = [bounds[0], pa - pa_span], [bounds[1], pa + pa_span]
    initial = np.clip([geometry["inclination_deg"], pa], lower, upper)
    fits = [least_squares(tilt_residual, np.clip(initial + [offset, 0], lower, upper),
                          args=(context,), bounds=(lower, upper), x_scale=[10., 10.],
                          ftol=1e-9, xtol=1e-8, gtol=1e-8, max_nfev=100)
            for offset in (-10., 0., 10.)]
    return min(fits, key=lambda fit: fit.cost), {"inclination": list(bounds), "pa": [pa - pa_span, pa + pa_span]}


def weighted_correlation(first, second, weight):
    numerator = np.sum(weight * first * second)
    denominator = np.sqrt(np.sum(weight * first**2) * np.sum(weight * second**2))
    return float(numerator / denominator) if denominator > 0 else None


def degeneracy_record(context, circular):
    angles = np.array([context["geometry"][key] for key in ("inclination_deg", "pa_deg")])
    amplitude = circular["coefficients"][0]
    step = 1e-3
    inclination = amplitude * (circular_design(angles + [step, 0], context)[:, 0]
                                - circular_design(angles - [step, 0], context)[:, 0]) / (2 * step)
    pa = amplitude * (circular_design(angles + [0, step], context)[:, 0]
                      - circular_design(angles - [0, step], context)[:, 0]) / (2 * step)
    amplitude_column = circular_design(angles, context)[:, 0]
    radial_column = np.sin(np.deg2rad(angles[0])) * np.sin(context["nominal_theta"])
    return {"inclination_c1_column_correlation": weighted_correlation(inclination, amplitude_column, context["weight"]),
            "inclination_c3_column_correlation": weighted_correlation(inclination, np.cos(3 * context["nominal_theta"]), context["weight"]),
            "pa_s1_column_correlation": weighted_correlation(pa, radial_column, context["weight"]),
            "pa_s3_column_correlation": weighted_correlation(pa, np.sin(3 * context["nominal_theta"]), context["weight"]),
            "interpretation": "Weighted derivative-column cosine, not covariance or significance; diagnose PA/s1/s3 and inclination/c1/c3 flow-geometry ambiguity"}


def side_record(context, design, mask):
    if np.sum(mask) < 2:
        return {"available": False, "pixel_count": int(np.sum(mask))}
    fit = linear_fit(design[:, :1], context, mask)
    residual = context["target"][mask] - fit["prediction"][mask]
    return {"available": True, "c1_kms": float(fit["coefficients"][0]), "pixel_count": int(np.sum(mask)),
            "residual_rms_kms": float(np.sqrt(np.average(residual**2, weights=context["weight"][mask])))}


def side_records(context, design, circular):
    prediction = circular["prediction"]
    result = {label: side_record(context, design, mask)
              for label, mask in (("approaching", prediction < 0), ("receding", prediction >= 0))}
    if all(result[label]["available"] for label in ("approaching", "receding")):
        result["c1_side_difference_kms"] = result["receding"]["c1_kms"] - result["approaching"]["c1_kms"]
    return result


def sector_omission(context, design):
    fits = [linear_fit(design, context, context["sector"] != sector)
            for sector in np.unique(context["sector"])]
    accepted = [fit["coefficients"] for fit in fits if fit["rank"] == design.shape[1]]
    if not accepted:
        return {"available": False}
    coefficients = np.array(accepted)
    return {"available": True, "full_rank_omissions": len(accepted),
            "coefficient_min_kms": coefficients.min(axis=0).tolist(),
            "coefficient_max_kms": coefficients.max(axis=0).tolist(),
            "coefficient_std_kms": coefficients.std(axis=0).tolist(),
            "interpretation": "Leave-one-sector-out descriptive spread; neither standard errors nor confidence intervals"}


def tilted_record(context, settings):
    solution, bounds = tilt_solution(context, settings)
    fit = linear_fit(circular_design(solution.x, context), context)
    geometry = context["geometry"] | dict(zip(("inclination_deg", "pa_deg"), solution.x.tolist()))
    radius = disk_coordinates(context, geometry)["radius"]
    return fit_record(fit, context, ["c1"]) | {"inclination_deg": float(solution.x[0]),
            "pa_deg": float(solution.x[1]), "success": bool(solution.success),
            "active_bounds": solution.active_mask.tolist(), "search_bounds_deg": bounds,
            "mapped_radius_quantiles_arcsec": np.quantile(radius, [.1, .5, .9]).tolist(),
            "assumption": "Circular flow only; no independent s1. Fixed nominal-ring pixels and sectors; fitted angles do not by themselves establish a warp"}


def quality_record(ring):
    counts = np.bincount(ring["sector"], minlength=ring["sector_count"])
    return {"pixel_count": len(ring["velocity"]), "occupied_sectors": int(np.sum(counts > 0)),
            "sector_pixel_count": counts.tolist(), "sector_count": ring["sector_count"],
            "radius_arcsec": ring["radius_arcsec"], "radius_inner_arcsec": ring["radius_inner_arcsec"],
            "radius_outer_arcsec": ring["radius_outer_arcsec"], "ring_index": ring["ring_index"]}


def analyze_ring(ring, geometry, settings=None):
    settings = {} if settings is None else settings
    quality = quality_record(ring)
    if quality["pixel_count"] < settings.get("min_pixels", 32) or quality["occupied_sectors"] < settings.get("min_sectors", 10):
        return quality | {"status": "insufficient_coverage"}
    context = ring | {"geometry": geometry, "weight": sector_weights(ring),
                      "target": ring["velocity"] - geometry["systemic_kms"]}
    design = harmonic_design(ring["nominal_theta"], geometry["inclination_deg"])
    circular, harmonic = linear_fit(design[:, :1], context), linear_fit(design, context)
    names = [f"{label}{number}" for number in range(1, 4) for label in ("c", "s")]
    result = quality | {"status": "ok", "circular": fit_record(circular, context, ["c1"]),
              "harmonic": fit_record(harmonic, context, names), "side_comparison": side_records(context, design, circular),
              "sector_omission": sector_omission(context, design), "degeneracy": degeneracy_record(context, circular)}
    if settings.get("fit_tilt", True):
        result["tilted_circular"] = tilted_record(context, settings)
    return result | {"weighting": "Each occupied nominal sector has unit total pixel weight; objective values are descriptive, not independent-pixel chi2"}
