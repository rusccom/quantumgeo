"""Beam-spaced sky samples from released NGC2403 THINGS velocity maps."""
import re
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS

from gqumond_disk_check.data_loader import metadata

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"


def sky_offsets(header, pixels):
    meta = metadata("NGC2403")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        ra, dec = WCS(header).celestial.pixel_to_world_values(pixels[1], pixels[0])
    dra = np.deg2rad(ra - meta["ra_deg"])
    dec, center = np.deg2rad(dec), np.deg2rad(meta["dec_deg"])
    denominator = np.sin(dec) * np.sin(center) + np.cos(dec) * np.cos(center) * np.cos(dra)
    east = np.cos(dec) * np.sin(dra) / denominator
    north = (np.sin(dec) * np.cos(center) - np.cos(dec) * np.sin(center) * np.cos(dra)) / denominator
    return east * 206264.80624709636, north * 206264.80624709636


def beam_parameters(header):
    match = re.findall(r"CLEAN BMAJ=\s*(\S+) BMIN=\s*(\S+) BPA=\s*(\S+)", str(header["HISTORY"]))
    major, minor, angle = np.array(match[-1], dtype=float)
    return {"major_arcsec": major * 3600, "minor_arcsec": minor * 3600, "pa_deg": angle}


def read_map(weighting):
    path = DATA / ("NGC_2403_" + weighting + "_MOM1_THINGS.FITS")
    values, header = fits.getdata(path, header=True)
    if header["BUNIT"].strip() != "METR/SEC":
        raise ValueError("THINGS moment-one velocity unit is not metres per second")
    return values.squeeze().astype(float) / 1000, header


def load_map(weighting="NA", stride=8):
    values, header = read_map(weighting)
    yy, xx = np.mgrid[0:values.shape[0]:stride, 0:values.shape[1]:stride]
    east, north = sky_offsets(header, (yy.ravel(), xx.ravel()))
    return {"east": east, "north": north, "velocity": values[yy, xx].ravel(),
            "pixel_y": yy.ravel(), "pixel_x": xx.ravel(), "weighting": weighting,
            "stride_pixels": stride, "beam": beam_parameters(header),
            "metadata": metadata("NGC2403")}


def default_geometry():
    return {"inclination_deg": 63.0, "pa_deg": 123.7, "systemic_kms": 132.8}


def default_selection(sky):
    return {"mask": np.isfinite(sky["velocity"]), "edges": np.arange(20.0, 1120.0, 20.0)}
