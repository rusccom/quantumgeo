"""Numerical convergence and conditional observational comparisons."""
import json

import numpy as np

from ngc2403_baryon_check.config import DATA, ROOT


def difference_metrics(actual, reference):
    difference = np.asarray(actual) - np.asarray(reference)
    return {"max_absolute_km_s": float(np.max(np.abs(difference))),
            "rms_km_s": float(np.sqrt(np.mean(difference**2)))}


def observation_metrics(row, samples, observations):
    velocity = np.interp(observations["radius_kpc"], samples, row["curves"]["gqumond"])
    residual = velocity - observations["velocity_kms"]
    normalized = residual / observations["error_kms"]
    inner = (observations["radius_kpc"] >= 2) & (observations["radius_kpc"] <= 4)
    return {"conditional_chi2": float(normalized @ normalized),
            "inner_2_4_chi2": float(normalized[inner] @ normalized[inner]),
            "rms_km_s": float(np.sqrt(np.mean(residual**2))),
            "newtonian_stars_vs_sparc": difference_metrics(row["newtonian_star_unit_ml_kms"], observations["disk_kms"]),
            "newtonian_gas_vs_sparc": difference_metrics(row["newtonian_gas_kms"], observations["gas_kms"])}


def convergence_record(nominal, fine, samples):
    inner = (samples >= 2) & (samples <= 4)
    result = {key: difference_metrics(nominal["curves"][key], fine["curves"][key])
              for key in ("qumond", "gqumond")}
    result["inner_2_4_gqumond"] = difference_metrics(nominal["curves"]["gqumond"][inner], fine["curves"]["gqumond"][inner])
    result["newtonian_stars"] = difference_metrics(nominal["newtonian_star_unit_ml_kms"], fine["newtonian_star_unit_ml_kms"])
    result["newtonian_gas"] = difference_metrics(nominal["newtonian_gas_kms"], fine["newtonian_gas_kms"])
    result["inner_tolerance_km_s"] = .02
    result["inner_within_tolerance"] = result["inner_2_4_gqumond"]["max_absolute_km_s"] < .02
    return result


def variant_summary(label, runs, samples, observations):
    row, baseline = runs["fine"][label], runs["fine"]["baseline"]
    inner = (samples >= 2) & (samples <= 4)
    screening = row["curves"]["gqumond"] - row["curves"]["qumond"]
    return {"name": label, "statistics": observation_metrics(row, samples, observations),
            "luminosity_lsun": row["luminosity_lsun"],
            "inclination_flux_ratio": row["inclined_luminosity_lsun"] / row["luminosity_lsun"],
            "change_from_baseline": difference_metrics(row["curves"]["gqumond"], baseline["curves"]["gqumond"]),
            "inner_2_4_change": difference_metrics(row["curves"]["gqumond"][inner], baseline["curves"]["gqumond"][inner]),
            "maximum_screening_change_on_export_grid_mm_s": float(1e6 * np.max(np.abs(screening))),
            "maximum_screening_change_at_observed_radii_mm_s": float(1e6 * np.max(np.abs(np.interp(observations["radius_kpc"], samples, screening)))),
            "convergence": convergence_record(runs["nominal"][label], row, samples)}


def gas_audit(data, context):
    reduction = json.loads((DATA / "map_reduction.json").read_text())
    source = next(row for row in reduction if row["name"] == "NGC2403")
    nominal, final = context["nominal_gas"], context["final_gas"]
    measured = data["gas"]["radius_kpc"][-1]
    return {"map_flux_jy_kms": source["flux_jy_kms"],
            "map_hi_mass_msun": source["total_hi_mass_msun"],
            "sparc_hi_mass_msun": source["sparc_hi_mass_msun"],
            "nominal_profile": {key: value for key, value in nominal.items() if key != "potential"},
            "fitted_inclination_profile": {key: value for key, value in final.items() if key != "potential"},
            "profile_hi_to_sparc_ratio": nominal["mass_with_helium_msun"] / 1.36 / source["sparc_hi_mass_msun"],
            "observations_beyond_nominal_profile": int(np.sum(data["observations"]["radius_kpc"] > measured)),
            "gas_scope": "Same measured HI, scale height, positive log spline and assumed outer tail; no gas refit or new molecular measurements.",
            "published_h2_omission_msun": 19456925.16831371,
            "existing_fixed_parameter_sensitivities": "gqumond_disk_check/results/nuisance_gas_sensitivity.json"}


def baseline_reproduction(row, samples, fit):
    calculated = np.interp(fit["observations"]["radius_kpc"], samples, row["curves"]["gqumond"])
    return difference_metrics(calculated, fit["velocity_nominal_projection_km_s"])


def interpretation():
    return {"status": "Controlled baryonic-input sensitivity, not a uniquely corrected mass model or a refit.",
            "dense_overlap": "One multiplicative transfer factor from published face-on SBdisk at overlapping SB>1 Lsun/pc2; detailed radial shape retained.",
            "dense_luminosity": "Same raw dense shape, independently normalized to published total luminosity.",
            "inner_only": "Raw dense inner shape normalized at the first published face-on point; all original outer input nodes retained.",
            "center": "Below each first input radius the shared spline has zero central slope and equal endpoint values; it is not a constant continuation and may overshoot.",
            "projection": "Saved final a0, M/L, distance, inclination and HI amplitude are fixed; synthetic axisymmetric stellar reprojection preserves luminosity.",
            "statistics": "Catalogue diagonal velocity-error objective only; no covariance, confidence level, posterior or exclusion.",
            "next_step": "Apply the same beam/channel/mask estimator to theory and a flexible circular control; these curves alone do not identify the cause of the residual."}
