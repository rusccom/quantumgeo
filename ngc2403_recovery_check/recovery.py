"""Prespecified noisy recovery and a wrong-geometry counterexample."""
import numpy as np

from ngc2403_noise_check import simulate_noise
from ngc2403_recovery_check.config import SETTINGS
from ngc2403_recovery_check.fitting import fit_cube, speed_uncertainty
from ngc2403_recovery_check.forward import render
from ngc2403_recovery_check.identifiability import rank_report
from ngc2403_recovery_check.model import monopole_speed


def recovery_record(fit, family, seed, weighting):
    reference_i = family["reference"]["inclination_deg"]
    speed = monopole_speed(fit["parameters"], reference_i)
    return {"seed": seed, "weighting": weighting, "fit": fit,
            "recovered_monopole_speed_kms": speed,
            "conditional_speed_sigma_kms": speed_uncertainty(fit, reference_i),
            "same_data_with_correct_lower_potential_geometry_kms": monopole_speed(fit["parameters"], family["lower_potential"]["inclination_deg"]),
            "same_data_with_correct_higher_potential_geometry_kms": monopole_speed(fit["parameters"], family["higher_potential"]["inclination_deg"]),
            "lower_truth_with_wrong_reference_geometry_bias_kms": speed - (SETTINGS["reference_monopole_speed_kms"] - SETTINGS["potential_difference_kms"])}


def noisy_recovery(context, operator, noise, truth, family):
    clean, records, first = render(truth, operator), [], {}
    for index, seed in enumerate(SETTINGS["noise_seeds"]):
        data = clean + simulate_noise(context, noise, seed)
        fit, jacobian = fit_cube(data, operator, noise)
        records.append(recovery_record(fit, family, seed, "correlated"))
        if index == 0:
            first = {"data": data, "fit": fit, "rank": rank_report(jacobian, fit["parameters"], family["reference"]["inclination_deg"])}
        if index < SETTINGS["iid_fit_seeds"]:
            iid, _ = fit_cube(data, operator, noise["alternatives"]["iid"])
            records.append(recovery_record(iid, family, seed, "iid_misspecified"))
        print({"seed": seed, "correlated_fit_monopole_kms": monopole_speed(fit["parameters"], family["reference"]["inclination_deg"])}, flush=True)
    return records, first


def ensemble_summary(records):
    summaries = {}
    for weighting in ("correlated", "iid_misspecified"):
        rows = [row for row in records if row["weighting"] == weighting]
        speed = np.array([row["recovered_monopole_speed_kms"] for row in rows])
        sigma = np.array([row["conditional_speed_sigma_kms"] for row in rows])
        error = speed - SETTINGS["reference_monopole_speed_kms"]
        summaries[weighting] = {"realizations": len(rows), "mean_speed_bias_kms": float(np.mean(error)),
                                "recovery_scatter_kms": float(np.std(speed, ddof=1)), "median_conditional_sigma_kms": float(np.median(sigma)),
                                "rms_standardized_error": float(np.sqrt(np.mean((error/sigma)**2))),
                                "within_1_96_sigma_fraction": float(np.mean(np.abs(error) <= 1.96*sigma)),
                                "speed_range_kms": [float(speed.min()), float(speed.max())],
                                "mean_rss_per_nominal_dof": float(np.mean([row["fit"]["rss_per_nominal_dof"] for row in rows]))}
    return summaries


def paired_noise_summary(records):
    seeds = {row["seed"] for row in records if row["weighting"] == "iid_misspecified"}
    paired = [row for row in records if row["seed"] in seeds]
    return {"same_realizations": sorted(seeds), "ensemble": ensemble_summary(paired),
            "interpretation": "Compare the same eight noisy cubes. This small subset cannot establish a universal covariance-error factor or precise coverage."}
