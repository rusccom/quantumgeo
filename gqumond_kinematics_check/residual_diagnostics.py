"""NGC2403 residual localization and conditional projection diagnostics, without fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISK = ROOT / "gqumond_disk_check"
OUTPUT = Path(__file__).parent / "results" / "residual_diagnostics.json"
SCENARIOS = ("baseline", "final", "bounded_nuisance")
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 13), (13, 22))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_data():
    path = DISK / "results" / "nuisance_fit.json"
    fits = load_json(path)
    source = load_json(DISK / "data" / "nuisance_sources.json")["galaxies"]["NGC2403"]
    beam = next(row for row in load_json(DISK / "data" / "map_reduction.json") if row["name"] == "NGC2403")
    return fits, source, beam, hashlib.sha256(path.read_bytes()).hexdigest()


def scenario_series(galaxy, source):
    observations, parameters = galaxy["observations"], galaxy["parameters"]
    radius = np.asarray(observations["radius_kpc"])
    observed, error = [np.asarray(observations[key]) for key in ("velocity_kms", "error_kms")]
    model = np.asarray(galaxy["velocity_nominal_projection_km_s"])
    sine0, sinefit = np.sin(np.deg2rad([source["inclination_deg"], parameters["inclination"]]))
    circular = model * sine0 / sinefit
    return {"radius_nominal_kpc": radius, "radius_model_kpc": radius * parameters["d"],
            "observed_nominal_km_s": observed, "error_nominal_km_s": error, "model_nominal_km_s": model,
            "observed_los_amplitude_km_s": observed * sine0, "model_los_amplitude_km_s": model * sine0,
            "error_los_amplitude_km_s": error * sine0, "fixed_circular_speed_km_s": circular,
            "required_delta_los_amplitude_km_s": (observed - model) * sine0,
            "standardized_model_minus_observed": (model - observed) / error,
            "required_sine_inclination": observed * sine0 / circular}


def angles_or_null(ratio):
    return [float(np.rad2deg(np.arcsin(value))) if 0 <= value <= 1 else None for value in ratio]


def point_rows(series):
    keys = list(series)
    rows = [dict(zip(keys, values)) for values in zip(*(series[key] for key in keys))]
    cumulative = np.cumsum(series["standardized_model_minus_observed"] ** 2)
    angle = angles_or_null(series["required_sine_inclination"])
    for index, row in enumerate(rows):
        row.update({"index_zero_based": index, "chi2_contribution": row["standardized_model_minus_observed"] ** 2,
                    "cumulative_chi2": cumulative[index], "conditional_required_inclination_deg": angle[index]})
    return rows


def selected_statistics(series, mask):
    residual = series["standardized_model_minus_observed"][mask]
    delta = series["required_delta_los_amplitude_km_s"][mask]
    error = series["error_los_amplitude_km_s"][mask]
    return {"points": int(mask.sum()), "chi2": float(residual @ residual),
            "mean_required_delta_los_km_s": float(np.mean(delta)),
            "weighted_mean_required_delta_los_km_s": float(np.sum(delta / error ** 2) / np.sum(1 / error ** 2)),
            "rms_required_delta_los_km_s": float(np.sqrt(np.mean(delta ** 2))),
            "range_required_delta_los_km_s": [float(delta.min()), float(delta.max())]}


def radial_band(series, bounds):
    radius = series["radius_nominal_kpc"]
    mask = (radius >= bounds[0]) & (radius < bounds[1])
    stats = selected_statistics(series, mask)
    total = np.sum(series["standardized_model_minus_observed"] ** 2)
    return {"nominal_radius_interval_kpc": list(bounds), "upper_boundary_exclusive": True,
            "chi2_fraction": stats["chi2"] / total, **stats}


def error_subsets(series):
    result = []
    total = np.sum(series["standardized_model_minus_observed"] ** 2)
    for threshold in (0.5, 1.0, 2.0):
        mask = series["error_nominal_km_s"] < threshold
        stats = selected_statistics(series, mask)
        result.append({"nominal_error_below_km_s": threshold, "chi2_fraction": stats["chi2"] / total, **stats})
    return result


def contribution_summary(series, rows):
    ranked = sorted(rows, key=lambda row: row["chi2_contribution"], reverse=True)
    weights = series["standardized_model_minus_observed"] ** 2
    cumulative = np.cumsum(weights) / weights.sum()
    quantiles = {str(q): float(series["radius_nominal_kpc"][np.searchsorted(cumulative, q)]) for q in (0.5, 0.9)}
    return {"top_ten_points": ranked[:10], "top_five_chi2_fraction": sum(r["chi2_contribution"] for r in ranked[:5]) / weights.sum(),
            "radial_chi2_quantiles_nominal_kpc": quantiles,
            "standardized_abs_above_3_count": int(np.count_nonzero(weights > 9)),
            "standardized_abs_above_5_count": int(np.count_nonzero(weights > 25)),
            "small_error_subsets": error_subsets(series)}


def inclination_diagnostic(series, inclination):
    ratio = series["required_sine_inclination"]
    valid = (ratio >= 0) & (ratio <= 1)
    angle = np.rad2deg(np.arcsin(ratio[valid]))
    observed, circular = series["observed_los_amplitude_km_s"], series["fixed_circular_speed_km_s"]
    error = series["error_los_amplitude_km_s"]
    floor = observed - np.clip(observed, 0, circular)
    return {"fitted_inclination_deg": inclination, "central_value_impossible_count": int((~valid).sum()),
            "impossible_nominal_radii_kpc": series["radius_nominal_kpc"][~valid],
            "maximum_required_sine": float(ratio.max()), "valid_angle_range_deg": [float(angle.min()), float(angle.max())],
            "valid_angle_delta_from_fit_range_deg": [float(angle.min() - inclination), float(angle.max() - inclination)],
            "still_impossible_after_one_sigma_reduction_count": int(np.count_nonzero(observed - error > circular)),
            "still_impossible_after_three_sigma_reduction_count": int(np.count_nonzero(observed - 3 * error > circular)),
            "unconstrained_per_point_projection_chi2_floor": float(np.sum((floor / error) ** 2)),
            "maximum_unavoidable_los_amplitude_mismatch_km_s": float(np.max(np.abs(floor)))}


def sign_runs(series):
    delta = series["required_delta_los_amplitude_km_s"]
    edges = np.r_[0, np.flatnonzero(np.sign(delta[1:]) != np.sign(delta[:-1])) + 1, len(delta)]
    result = []
    for start, stop in zip(edges[:-1], edges[1:]):
        result.append({"points": int(stop - start), "first_nominal_radius_kpc": series["radius_nominal_kpc"][start],
                       "last_nominal_radius_kpc": series["radius_nominal_kpc"][stop - 1],
                       "required_amplitude_direction": "increase" if delta[start] > 0 else "decrease",
                       "mean_required_delta_los_km_s": float(delta[start:stop].mean())})
    return sorted(result, key=lambda row: row["points"], reverse=True)


def correlation_diagnostic(series):
    delta = series["required_delta_los_amplitude_km_s"]
    standardized = series["standardized_model_minus_observed"]
    return {"neighbor_residual_pearson": float(np.corrcoef(delta[:-1], delta[1:])[0, 1]),
            "neighbor_standardized_residual_pearson": float(np.corrcoef(standardized[:-1], standardized[1:])[0, 1]),
            "longest_sign_runs": sign_runs(series)[:5],
            "interpretation": "Descriptive correlation of residuals ordered by nonuniform radius; a smooth model mismatch can create it. It is not an estimate of observational covariance, independent sample count, or a significance test."}


def analyze_scenario(name, fit, source):
    galaxy = next(row for row in fit["galaxies"] if row["name"] == "NGC2403")
    series = scenario_series(galaxy, source)
    rows = point_rows(series)
    stats = selected_statistics(series, np.ones(len(rows), dtype=bool))
    return {"scenario": name, "parameters": galaxy["parameters"], "summary": stats,
            "fraction_of_three_galaxy_data_chi2": stats["chi2"] / fit["data_chi2"],
            "saved_chi2_reproduction_absolute_error": abs(stats["chi2"] - galaxy["data_chi2"]),
            "radial_bands": [radial_band(series, bounds) for bounds in BANDS],
            "contributions": contribution_summary(series, rows), "inclination": inclination_diagnostic(series, galaxy["parameters"]["inclination"]),
            "residual_correlation": correlation_diagnostic(series), "points": rows}


def sampling_diagnostic(galaxy, source, beam):
    radius = np.asarray(galaxy["observations"]["radius_kpc"])
    angle = radius / (source["distance_mpc"] * 1000) * 206265
    difference = np.diff(angle)
    major, minor = beam["beam_arcsec"]
    return {"nominal_distance_mpc": source["distance_mpc"], "things_moment_zero_beam_fwhm_arcsec": [major, minor],
            "things_beam_geometric_mean_arcsec": float(np.sqrt(major * minor)),
            "nominal_radius_range_kpc": [float(radius.min()), float(radius.max())],
            "rotation_curve_neighbor_spacing_arcsec_min_median_max": [float(difference.min()), float(np.median(difference)), float(difference.max())],
            "neighbor_intervals_narrower_than_things_beam_major": int(np.count_nonzero(difference < major)),
            "inner_under_4kpc_median_spacing_arcsec": float(np.median(difference[radius[1:] < 4])),
            "outer_over_4kpc_median_spacing_arcsec": float(np.median(difference[radius[:-1] > 4])),
            "scope": "The quoted beam is from the local THINGS gas-density map. SPARC labels this galaxy's kinematics Da06,Fr02, not the THINGS de Blok2008 curve. These angular ratios do not determine the SPARC rotation-curve covariance or justify rescaling its chi2."}


def source_notes():
    return [{"url": "https://arxiv.org/html/1803.00022v2", "locations": "Eq.5 and section4.1",
             "finding": "Inclination rescales observed speed and its error together. SPARC velocity uncertainties include fit and approaching/receding asymmetry contributions; a purely Gaussian description is an approximation."},
            {"url": "https://arxiv.org/html/0810.2100", "locations": "Sections III.6, IV.3 and VII.4.1",
             "finding": "THINGS uses two radial samples per beam and cautions that its curve points are not fully independent. Its uncertainties combine ring scatter and side asymmetry. For NGC2403 it obtains mean inclination62.9deg and PA123.7deg; beyond roughly13kpc extracted velocities depend on minor-axis information, weighting and masking. These THINGS statements are contextual, not a supplied covariance for the separate SPARC curve."}]


def calculation_scope():
    return {"data": "Only the saved NGC2403 compressed rotation curves and predictions are analyzed; no new fit or data selection.",
            "velocity": "LOS denotes projected rotation amplitude along the receding major axis relative to systemic velocity. This is not an individual velocity-map pixel residual.",
            "sign": "required_delta_los=observed_los-model_los; positive means the predicted projected amplitude must increase.",
            "inclination": "i_required(R)=arcsin[u_observed/Vc_fixed]. Radii, circular-speed field, baryon geometry, distance and all dynamical parameters are held fixed. Values outside [0,1] have no real inclination and are stored as null angles, not clipped solutions.",
            "projection_floor": "The algebraic chi2 floor lets each point independently choose any sine in [0,1] at fixed Vc. It is not a fitted warp, a physical minimum for a self-consistently changed disk, or a theory-exclusion statistic.",
            "radial_bands": "Bins use nominal SPARC radii at3.16Mpc, hence fixed angular regions across fits. Each point also carries its distance-scaled model radius.",
            "statistics": "No observational covariance is fitted or invented. Small-error subset contributions and residual correlations are diagnostics, not reasons to discard points or inflate errors."}


def json_default(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def main():
    fits, source, beam, digest = input_data()
    galaxy = next(row for row in fits["final"]["galaxies"] if row["name"] == "NGC2403")
    result = {"input": "gqumond_disk_check/results/nuisance_fit.json", "input_sha256": digest,
              "scope": calculation_scope(), "sources": source_notes(), "sampling": sampling_diagnostic(galaxy, source, beam),
              "scenarios": [analyze_scenario(name, fits[name], source) for name in SCENARIOS]}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, default=json_default, allow_nan=False), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
