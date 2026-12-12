"""Independent Gaia foreground masks, with explicit radius sensitivity."""
import numpy as np
from astropy.time import Time
from scipy.ndimage import map_coordinates

from ngc2403_source_check.download import DATA
from ngc2403_source_check.geometry import core_wcs


def catalogue_pixels(sky):
    catalogue = np.genfromtxt(DATA / "gaia_foreground.csv", delimiter=",", names=True)
    delta = Time(sky["header"]["MJD_OBS"], format="mjd").jyear - catalogue["ref_epoch"]
    ra = catalogue["ra"] + np.nan_to_num(catalogue["pmra"]) * delta / (3.6e6 * np.cos(np.deg2rad(catalogue["dec"])))
    dec = catalogue["dec"] + np.nan_to_num(catalogue["pmdec"]) * delta / 3.6e6
    x, y = sky["wcs"].world_to_pixel_values(ra, dec)
    radius = np.clip(8 * 10**(.12 * (16 - catalogue["phot_g_mean_mag"])), 8, 100)
    return {"x": x / sky["stride"], "y": y / sky["stride"], "radius": radius / sky["pixel_scale_arcsec"],
            "magnitude": catalogue["phot_g_mean_mag"]}


def disk_mask(shape, position):
    x, y, radius = position
    x0, x1 = max(0, int(x - radius)), min(shape[1], int(x + radius) + 2)
    y0, y1 = max(0, int(y - radius)), min(shape[0], int(y + radius) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return (slice(y0, y1), slice(x0, x1)), (xx - x)**2 + (yy - y)**2 <= radius**2


def foreground_mask(sky, scale=1.):
    stars = catalogue_pixels(sky)
    mask = np.zeros(sky["image"].shape, dtype=bool)
    for x, y, radius in zip(stars["x"], stars["y"], stars["radius"] * scale):
        patch = disk_mask(mask.shape, (x, y, radius))
        if patch is not None:
            mask[patch[0]] |= patch[1]
    return mask, {"catalogue_count": len(stars["x"]), "radius_scale": scale,
                  "image_mask_fraction": float(mask.mean()), "epoch_jyear": float(Time(sky["header"]["MJD_OBS"], format="mjd").jyear)}


def channel4(sky):
    from astropy.io import fits
    image, header = fits.getdata(DATA / "ngc2403_v7.phot.4.fits", header=True)
    x, y = core_wcs(header).world_to_pixel_values(sky["ra"], sky["dec"])
    return map_coordinates(image, np.array([y, x]), order=1, mode="constant", cval=np.nan, prefilter=False)


def astrometry_record(sky):
    stars, offsets = catalogue_pixels(sky), []
    for x, y, magnitude in zip(stars["x"], stars["y"], stars["magnitude"]):
        patch = disk_mask(sky["image"].shape, (x, y, 3.)) if magnitude < 15 else None
        if patch is None or not np.isfinite(sky["image"][patch[0]]).any():
            continue
        values = np.where(patch[1], sky["image"][patch[0]], np.nan)
        if not np.isfinite(values).any():
            continue
        iy, ix = np.unravel_index(np.nanargmax(values), values.shape)
        offsets.append(np.hypot(ix + patch[0][1].start - x, iy + patch[0][0].start - y) * sky["pixel_scale_arcsec"])
    return {"bright_stars_count": len(offsets), "nearest_peak_offset_arcsec_quantiles": np.quantile(offsets, [.5, .9]).tolist(),
            "method": "Independent Gaia proper-motion propagated positions to nearest IRAC1 peak within3 analysis pixels; diagnostic, not an astrometric refit."}
