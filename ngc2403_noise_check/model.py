"""PSD matrix-normal models, reproducible simulation and matching whitening."""
from math import erfc
import numpy as np
from scipy.linalg import solve_triangular

from ngc2403_noise_check.inputs import centered_channels, noise_inputs, off_line_mask
from ngc2403_noise_check.spatial import spatial_covariance, spatial_geometry
from ngc2403_noise_check.spectral import channel_support, spectral_covariance


def factor_covariance(covariance):
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] <= 0:
        raise ValueError("The bounded covariance is not positive definite")
    factor = np.linalg.cholesky(covariance)
    error = float(np.max(np.abs(factor @ factor.T - covariance)))
    return factor, {"minimum_eigenvalue": float(eigenvalues[0]), "maximum_eigenvalue": float(eigenvalues[-1]),
                    "factor_max_absolute_error": error, "effective_rank": float(np.trace(covariance)**2 / np.sum(covariance**2)),
                    "positive_definite": bool(eigenvalues[0] > 0), "factor_pass": error < 1e-10}


def pack_model(data, covariance, diagnostics, mask):
    spatial_factor, spatial_record = factor_covariance(covariance["spatial"])
    channel_factor, channel_record = factor_covariance(covariance["channel"])
    diagnostics.update({"spatial_psd": spatial_record, "channel_psd": channel_record,
                        "support": channel_support(mask, covariance["channel"])})
    return {"name": diagnostics["name"], "diagnostics": diagnostics, "off_line_mask": mask,
            "spatial_covariance": covariance["spatial"], "channel_covariance": covariance["channel"],
            "spatial_factor": spatial_factor, "channel_factor": channel_factor,
            "normalized_std": np.full(len(mask), covariance["normalized_std"]),
            **{key: data[key] for key in ("noise_jy_beam", "baseline_jy_beam", "positions_arcsec", "sample_indices", "axis_kms")}}


def calibrated_model(data, geometry, exclusion, centered=False):
    mask = off_line_mask(data, exclusion)
    residual, means = centered_channels(data["normalized"], mask)
    values = residual if centered else data["normalized"]
    spatial, spatial_record = spatial_covariance(values, mask, geometry)
    channel, spectral_record = spectral_covariance(values, mask)
    sigma = float(np.sqrt(np.mean(values[mask]**2)))
    diagnostics = {"name": "centered_separable" if centered else f"empirical_mask{exclusion:g}",
                   "exclusion_kms": exclusion, "channel_means_removed": centered, "spectral": spectral_record,
                   "spatial": spatial_record, "beam": geometry["beam"], "normalized_std": sigma,
                   "channel_mean_rms": float(np.sqrt(np.mean(means**2))), "channel_means": means.tolist(),
                   "tail_fraction_abs_gt3": float(np.mean(np.abs(values[mask]) > 3*sigma)),
                   "standard_gaussian_tail_fraction_abs_gt3": erfc(3/np.sqrt(2)),
                   "normalized_off_line_mean": float(np.mean(values[mask]))}
    return pack_model(data, {"spatial": spatial, "channel": channel, "normalized_std": sigma}, diagnostics, mask)


def covariance_variant(model, name, spatial, channel):
    diagnostics = {"name": name, "parent": model["name"], "normalized_std": float(model["normalized_std"][0]),
                   "scope": "Controlled covariance sensitivity with the same normalization and off-line mask"}
    return pack_model(model, {"spatial": spatial, "channel": channel, "normalized_std": model["normalized_std"][0]},
                      diagnostics, model["off_line_mask"])


def estimate_noise(context):
    data = noise_inputs(context)
    geometry = spatial_geometry(context, data["positions_arcsec"])
    model = calibrated_model(data, geometry, 80.)
    shape = data["normalized"].shape
    model["alternatives"] = {"iid": covariance_variant(model, "iid", np.eye(shape[0]), np.eye(shape[1])),
                             "beam_spectral": covariance_variant(model, "beam_spectral", geometry["beam_covariance"], model["channel_covariance"]),
                             "centered_separable": calibrated_model(data, geometry, 80., True),
                             "mask60": calibrated_model(data, geometry, 60.), "mask100": calibrated_model(data, geometry, 100.)}
    model["normalized_observed_off_line"] = np.where(model["off_line_mask"], data["normalized"], np.nan)
    model["original_mask50"] = off_line_mask(data, 50.)
    return model


def simulate_noise(context, model, seed):
    if not np.array_equal(context["indices"], model["sample_indices"]) or not np.array_equal(context["axis"], model["axis_kms"]):
        raise ValueError("The noise model and requested context have different sample/channel ordering")
    shape = (len(model["sample_indices"]), len(model["axis_kms"]))
    standard = np.random.default_rng(seed).standard_normal(shape)
    correlated = model["spatial_factor"] @ standard @ model["channel_factor"].T
    return model["normalized_std"][:, None] * correlated


def whiten(residual, model):
    scaled = np.asarray(residual) / model["normalized_std"][:, None]
    spatial = solve_triangular(model["spatial_factor"], scaled, lower=True)
    return solve_triangular(model["channel_factor"], spatial.T, lower=True).T
