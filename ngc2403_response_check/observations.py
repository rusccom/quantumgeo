"""Conditional comparisons retain physical brightness and correlated noise."""
import numpy as np

from ngc2403_forward_check.spectra import channel_edges, extract_models
from ngc2403_noise_check import whiten


def cube_residuals(profiles, observed, noise):
    predicted_white, observed_white = whiten(profiles, noise), whiten(observed, noise)
    factor = float(np.sum(predicted_white*observed_white)/np.sum(predicted_white**2))
    residual = observed-profiles
    return {"raw_rms_original_noise_units": float(np.sqrt(np.mean(residual**2))),
            "whitened_rms_conditional_noise_model": float(np.sqrt(np.mean((observed_white-predicted_white)**2))),
            "single_global_flux_factor_diagnostic": factor,
            "whitened_rms_after_diagnostic_global_factor": float(np.sqrt(np.mean((observed_white-factor*predicted_white)**2))),
            "scope": "All61 channels, original off-line baseline subtraction; no fitted per-ray background/amplitude, no probability or degrees-of-freedom interpretation. Global factor is descriptive only."}


def brightness_residuals(context, profiles, noise):
    region = context["region"]
    observed = region["image"][region["sample_y"], region["sample_x"]]/1000.
    lower, upper = channel_edges(context["axis"])
    predicted = np.sum(profiles*(upper-lower), axis=1)*noise["noise_jy_beam"]
    ratio = predicted/observed
    return {"observed_mom0_jy_beam_kms": observed, "predicted_in_cube_jy_beam_kms": predicted,
            "report": {"prediction_over_MOM0_quantiles": np.quantile(ratio, [.1, .5, .9]).tolist(),
                       "relative_spatial_brightness_rms": float(np.sqrt(np.mean((predicted-observed)**2)/np.mean(observed**2))),
                       "scope": "MOM0 uses the published emission mask, whereas predicted flux integrates all channels of this cube; differences include mask/finite-bandpass effects."}}


def compare_prediction(context, profiles, observed, noise):
    estimators = extract_models(context, profiles)
    residual = estimators["gaussian"]-context["observed"]
    brightness = brightness_residuals(context, profiles, noise)
    report = {"samples": len(residual), "channels": len(context["axis"]),
              "matched_gaussian_velocity_rms_kms": float(np.sqrt(np.mean(residual**2))),
              "matched_gaussian_velocity_mean_residual_kms": float(np.mean(residual)),
              "matched_gaussian_width_median_kms": float(np.median(estimators["fitted_width"])),
              "brightness": brightness["report"], "cube": cube_residuals(profiles, observed, noise)}
    arrays = {"predicted_gaussian_kms": estimators["gaussian"], "observed_gaussian_kms": context["observed"],
              "predicted_width_kms": estimators["fitted_width"], "velocity_residual_kms": residual,
              "observed_mom0_jy_beam_kms": brightness["observed_mom0_jy_beam_kms"],
              "predicted_in_cube_jy_beam_kms": brightness["predicted_in_cube_jy_beam_kms"]}
    return report, arrays
