"""Core TAN geometry of distortion-corrected SINGS mosaics; NE disk convention."""
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from gqumond_disk_check.evaluation import model_data
from ngc2403_source_check.download import DATA

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"


def context():
    saved = json.loads((ROOT / "ngc2403_bisymmetric_check/results/results.json").read_text())
    data = model_data("NGC2403")
    return {"parameters": saved["fixed_parameters"], "metadata": data["metadata"], "data": data}


def core_wcs(header):
    keys = ("NAXIS", "NAXIS1", "NAXIS2", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2",
            "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "RADESYS", "EQUINOX")
    return WCS(fits.Header({key: header[key] for key in keys if key in header}))


def tangent_offsets(ra, dec, meta):
    delta = np.deg2rad(ra - meta["ra_deg"])
    dec, center = np.deg2rad(dec), np.deg2rad(meta["dec_deg"])
    denominator = np.sin(dec) * np.sin(center) + np.cos(dec) * np.cos(center) * np.cos(delta)
    east = np.cos(dec) * np.sin(delta) / denominator
    north = (np.sin(dec) * np.cos(center) - np.cos(dec) * np.sin(center) * np.cos(delta)) / denominator
    return east, north


def disk_coordinates(sky, settings):
    angle = np.deg2rad(settings["pa_deg"])
    x = sky["east"] * np.sin(angle) + sky["north"] * np.cos(angle)
    y = (-sky["east"] * np.cos(angle) + sky["north"] * np.sin(angle)) / np.cos(np.deg2rad(settings["inclination_deg"]))
    return {"radius": np.hypot(x, y) * settings["distance_mpc"] * 1000, "theta": np.arctan2(y, x)}


def load_map(data, stride=2):
    image, header = fits.getdata(DATA / "ngc2403_v7.phot.1.fits", header=True)
    weight = fits.getdata(DATA / "ngc2403_v7.phot.1_wt.fits")[::stride, ::stride]
    image = image[::stride, ::stride].astype(float)
    y, x = np.indices(image.shape, dtype=float)
    world = core_wcs(header)
    ra, dec = world.pixel_to_world_values(x * stride, y * stride)
    east, north = tangent_offsets(ra, dec, data["metadata"])
    return {"image": image, "weight": weight, "header": header, "wcs": world,
            "east": east, "north": north, "ra": ra, "dec": dec, "stride": stride,
            "pixel_scale_arcsec": abs(header["CD2_2"]) * 3600 * stride}


def settings(data, inclination=None):
    return {"pa_deg": data["metadata"]["pa_deg"], "distance_mpc": data["parameters"]["distance"],
            "inclination_deg": data["parameters"]["inclination"] if inclination is None else inclination}
