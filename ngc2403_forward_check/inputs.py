"""Matched observed spectra and a padded native sky grid for a beam experiment."""
from pathlib import Path

import numpy as np
from astropy.io import fits

from gqumond_kinematics_check.cube_velocity import spectral_axis
from gqumond_kinematics_check.map_loader import DATA, RESULTS, load_map, sky_offsets
from gqumond_kinematics_check.theory_projection import galaxy_fit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"
MOMENT = ROOT / "gqumond_disk_check/data/NGC_2403_NA_MOM0_THINGS.FITS"


def matched_samples():
    sky = load_map()
    with np.load(RESULTS / "spectral_profile_check.npz") as saved:
        accepted = saved["accepted"]
        indices = saved["sample_indices"][accepted]
        observed = saved["gaussian_peak"][accepted]
        amplitude = saved["gaussian_parameters"][accepted, 0]
        width = saved["gaussian_parameters"][accepted, 2]
    return {"sky": sky, "indices": indices, "observed": observed,
            "amplitude": amplitude, "observed_width": width}


def image_region(samples, padding=96):
    sky, indices = samples["sky"], samples["indices"]
    y, x = sky["pixel_y"][indices], sky["pixel_x"][indices]
    bounds = (int(y.min() - padding), int(y.max() + padding + 1),
              int(x.min() - padding), int(x.max() + padding + 1))
    with fits.open(MOMENT, memmap=True) as hdus:
        header = hdus[0].header.copy()
        image = hdus[0].data.squeeze()[bounds[0]:bounds[1], bounds[2]:bounds[3]].astype(float)
    yy, xx = np.mgrid[bounds[0]:bounds[1], bounds[2]:bounds[3]]
    east, north = sky_offsets(header, (yy, xx))
    return {"image": image, "header": header, "bounds": bounds,
            "east": east, "north": north, "sample_y": y - bounds[0], "sample_x": x - bounds[2]}


def theory_curve():
    saved = galaxy_fit()
    velocity = np.asarray(saved["velocity_nominal_projection_km_s"])
    return {"radius": np.asarray(saved["observations"]["radius_kpc"]),
            "amplitude": velocity * np.sin(np.deg2rad(63.0)),
            "inclination_deg": saved["parameters"]["inclination"], "pa_deg": 123.7,
            "systemic_kms": 132.8}


def load_context():
    samples = matched_samples()
    header = fits.getheader(DATA / "NGC_2403_NA_CUBE_THINGS.FITS")
    region = image_region(samples)
    keys = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CROTA2")
    if any(not np.isclose(header[key], region["header"][key], rtol=0, atol=1e-10) for key in keys):
        raise ValueError("Cube and moment-zero grids differ")
    return samples | {"region": region, "axis": spectral_axis(header), "theory": theory_curve()}
