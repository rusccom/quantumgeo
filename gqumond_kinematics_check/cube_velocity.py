"""High-signal peak velocities from the released THINGS spectral cube."""
import json
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS

from gqumond_kinematics_check.map_loader import DATA, RESULTS, load_map, read_map


def spectral_axis(header):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        spectral = WCS(header).spectral
    if spectral.world_axis_units != ["m.s**-1"] and spectral.world_axis_units != ["m/s"]:
        raise ValueError("Expected optical velocity spectral WCS in m/s")
    return spectral.pixel_to_world_values(np.arange(header["NAXIS3"])) / 1000


def read_spectra(sky):
    indices = np.flatnonzero(np.isfinite(sky["velocity"]))
    with fits.open(DATA / "NGC_2403_NA_CUBE_THINGS.FITS", memmap=True) as hdus:
        header = hdus[0].header.copy()
        spectra = hdus[0].data[0, :, sky["pixel_y"][indices], sky["pixel_x"][indices]].astype(float)
    _, moment_header = read_map("NA")
    keys = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CROTA2")
    if any(not np.isclose(header[key], moment_header[key], rtol=0, atol=1e-10) for key in keys):
        raise ValueError("Cube and moment-map celestial grids differ")
    return indices, spectra, spectral_axis(header)


def noise_estimates(spectra, velocity, reference):
    outside = np.abs(velocity[None, :] - reference[:, None]) > 50
    line_free = np.where(outside, spectra, np.nan)
    baseline = np.nanmedian(line_free, axis=1)
    sigma = 1.4826 * np.nanmedian(np.abs(line_free - baseline[:, None]), axis=1)
    return baseline, sigma


def peak_locations(spectra, velocity, reference):
    window = np.abs(velocity[None, :] - reference[:, None]) <= 40
    return np.argmax(np.where(window, spectra, -np.inf), axis=1)


def parabolic_peak(spectra, indices, velocity):
    middle = np.clip(indices, 1, len(velocity) - 2)
    rows = np.arange(len(indices))
    left, peak, right = (spectra[rows, middle + offset] for offset in (-1, 0, 1))
    curvature = left - 2 * peak + right
    offset = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(peak), where=curvature < 0)
    center = np.interp(middle + offset, np.arange(len(velocity)), velocity)
    valid = (middle == indices) & (curvature < 0) & (np.abs(offset) <= 0.5)
    return center, peak, np.minimum(left, right), valid


def derive_peak_values(spectra, velocity, reference):
    baseline, sigma = noise_estimates(spectra, velocity, reference)
    signal = spectra - baseline[:, None]
    indices = peak_locations(signal, velocity, reference)
    center, peak, neighbor, valid = parabolic_peak(signal, indices, velocity)
    valid &= (sigma > 0) & np.isfinite(sigma) & (neighbor > 2 * sigma)
    valid &= np.abs(center - reference) < 35
    snr = np.divide(peak, sigma, out=np.zeros_like(peak), where=sigma > 0)
    return {"peak_velocity_kms": center, "snr": snr, "noise_jy_beam": sigma, "valid": valid}


def extract_peaks(sky):
    indices, spectra, velocity = read_spectra(sky)
    result = derive_peak_values(spectra, velocity, sky["velocity"][indices])
    result.update({"sample_indices": indices, "spectral_velocity_kms": velocity,
                   "pixel_y": sky["pixel_y"][indices], "pixel_x": sky["pixel_x"][indices]})
    return result


def peak_map(sky, samples, minimum_snr=8):
    velocity = np.full_like(sky["velocity"], np.nan)
    good = samples["valid"] & (samples["snr"] >= minimum_snr)
    velocity[samples["sample_indices"][good]] = samples["peak_velocity_kms"][good]
    return sky | {"velocity": velocity, "estimator": "three-channel parabolic peak", "minimum_snr": minimum_snr}


def main():
    sky = load_map()
    samples = extract_peaks(sky)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "cube_peak_samples.npz", **samples)
    summary = {"sampled_spectra": len(samples["sample_indices"]), "stride_pixels": sky["stride_pixels"],
               "snr8_accepted": int(np.isfinite(peak_map(sky, samples)["velocity"]).sum()),
               "noise_median_jy_beam": float(np.median(samples["noise_jy_beam"])),
               "velocity_convention": "FITS nonlinear FELO-HEL spectral WCS; optical heliocentric km/s",
               "scope": "Diagnostic peak estimator, not a Hermite/bulk fit or a 3D tilted-ring model. Threshold sensitivity and matched-pixel comparison are required."}
    (RESULTS / "cube_peak_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
