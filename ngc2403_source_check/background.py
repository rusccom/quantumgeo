"""Residual sky after the SINGS BACK_SUB product, with spatial uncertainty."""
import numpy as np


def residual_sky(sky, coordinates, foreground):
    valid = np.isfinite(sky["image"]) & (sky["weight"] >= 20) & ~foreground
    keep = valid & (coordinates["radius"] > 12.) & (coordinates["radius"] < 25.)
    values = sky["image"][keep]
    median = np.median(values)
    scatter = 1.4826 * np.median(np.abs(values - median))
    clipped = keep & (np.abs(sky["image"] - median) < 3 * scatter)
    design = np.column_stack([np.ones(clipped.sum()), sky["east"][clipped] * 1000, sky["north"][clipped] * 1000])
    coefficients = np.linalg.lstsq(design, sky["image"][clipped], rcond=None)[0]
    plane = coefficients[0] + coefficients[1] * sky["east"] * 1000 + coefficients[2] * sky["north"] * 1000
    sector = np.floor((coordinates["theta"] % (2*np.pi)) / (np.pi/6)).astype(int)
    boxes = [float(np.median(sky["image"][clipped & (sector == index)])) for index in range(12) if np.sum(clipped & (sector == index)) > 100]
    return {"valid": valid, "constant": float(median), "plane": plane,
            "record": {"BACK_SUB": bool(sky["header"].get("BACK_SUB")), "residual_median_MJy_sr": float(median),
                       "pixel_mad_sigma_MJy_sr": float(scatter), "sky_sector_medians_MJy_sr": boxes,
                       "sky_sector_scatter_MJy_sr": float(np.std(boxes)), "plane_coefficients": coefficients.tolist(),
                       "sky_pixel_count": int(keep.sum()), "scope": "Residual sky only; SINGS background already subtracted. Sector scatter is systematic sensitivity, not a formal independent-pixel error."}}
