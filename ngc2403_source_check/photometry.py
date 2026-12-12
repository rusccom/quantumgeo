"""Measured IRAC harmonic variants with foreground, sky and geometry sensitivity."""
import numpy as np

from ngc2403_source_check.background import residual_sky
from ngc2403_source_check.geometry import disk_coordinates, settings
from ngc2403_source_check.harmonics import measure
from ngc2403_source_check.masking import astrometry_record, channel4, foreground_mask


def main_measurement(sky, data):
    coordinates = disk_coordinates(sky, settings(data))
    foreground, mask_record = foreground_mask(sky)
    background = residual_sky(sky, coordinates, foreground)
    image = sky["image"] - background["constant"]
    rows = measure(sky, coordinates, background["valid"], image)
    return {"rows": rows, "coordinates": coordinates, "foreground": foreground, "background": background,
            "image": image, "mask": mask_record, "astrometry": astrometry_record(sky)}


def sensitivity_measurements(sky, data, primary):
    foreground, mask_record = foreground_mask(sky, 1.5)
    valid = primary["background"]["valid"] & ~foreground
    infrared8 = channel4(sky)
    dusty = np.isfinite(infrared8) & (infrared8 > .5) & (infrared8 > 5 * primary["image"])
    coordinates = disk_coordinates(sky, settings(data, 63.))
    return {"larger_foreground_mask": measure(sky, primary["coordinates"], valid, primary["image"]),
            "sky_plane": measure(sky, primary["coordinates"], primary["background"]["valid"], sky["image"] - primary["background"]["plane"]),
            "dust_bright_veto": measure(sky, primary["coordinates"], primary["background"]["valid"] & ~dusty, primary["image"]),
            "inclination63": measure(sky, coordinates, primary["background"]["valid"], primary["image"]),
            "records": {"larger_mask": mask_record, "dust_veto_fraction": float(np.mean(dusty & primary["background"]["valid"])),
                        "dust_veto": "Chosen sensitivity only: IRAC4>0.5MJy/sr and IRAC4/IRAC1>5. Not ICA or a calibrated dust correction; real stellar light can also be removed."}}
