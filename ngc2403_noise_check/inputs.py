"""Read only the matched spectra and preserve the original normalization."""
import numpy as np
from astropy.io import fits

from gqumond_kinematics_check.cube_velocity import noise_estimates
from gqumond_kinematics_check.map_loader import DATA


def noise_inputs(context):
    sky, indices = context["sky"], context["indices"]
    with fits.open(DATA / "NGC_2403_NA_CUBE_THINGS.FITS", memmap=True) as hdus:
        raw = hdus[0].data[0, :, sky["pixel_y"][indices], sky["pixel_x"][indices]].astype(float)
    reference = sky["velocity"][indices]
    baseline, sigma = noise_estimates(raw, context["axis"], reference)
    if np.any(~np.isfinite(sigma) | (sigma <= 0)) or not np.all(np.isfinite(raw)):
        raise ValueError("Noise calibration requires finite matched spectra and positive original MAD scales")
    return {"normalized": (raw - baseline[:, None]) / sigma[:, None], "noise_jy_beam": sigma,
            "baseline_jy_beam": baseline, "reference_kms": reference, "axis_kms": context["axis"],
            "sample_indices": indices, "positions_arcsec": np.column_stack((sky["east"][indices], sky["north"][indices]))}


def off_line_mask(data, exclusion):
    return np.abs(data["axis_kms"][None, :] - data["reference_kms"][:, None]) > exclusion


def centered_channels(values, mask):
    means = np.sum(np.where(mask, values, 0.), axis=0) / mask.sum(axis=0)
    return values - means, means
