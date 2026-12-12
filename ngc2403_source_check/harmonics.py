"""Masked cell-averaged Fourier fits; no use of velocity observations."""
import numpy as np


def angular_design(theta):
    return np.column_stack([np.ones(np.size(theta))] + [function(order * theta) for order in range(1, 5) for function in (np.cos, np.sin)])


def cell_values(sky, coordinates, valid, image):
    radial = np.floor(coordinates["radius"] / .2).astype(int)
    sector = np.floor((coordinates["theta"] % (2*np.pi)) * 72 / (2*np.pi)).astype(int) % 72
    keep = valid & (radial >= 0) & (radial < 65) & np.isfinite(image)
    indices = radial[keep] * 72 + sector[keep]
    count = np.bincount(indices, minlength=65*72).reshape(65, 72)
    total = np.bincount(indices, image[keep], minlength=65*72).reshape(65, 72)
    basis = angular_design(coordinates["theta"][keep])
    design = np.array([np.bincount(indices, basis[:, column], minlength=65*72).reshape(65, 72) for column in range(9)])
    return count, np.divide(total, count, out=np.zeros_like(total), where=count > 0), np.moveaxis(np.divide(design, count[None], out=np.zeros_like(design), where=count[None] > 0), 0, -1)


def fit_ring(index, count, image, design):
    keep = count > 1
    if keep.sum() < 54:
        return None
    coefficients, _, rank, singular = np.linalg.lstsq(design[keep], image[keep], rcond=None)
    jackknife = [np.linalg.lstsq(design[keep & (np.arange(72)//6 != sector)], image[keep & (np.arange(72)//6 != sector)], rcond=None)[0]
                 for sector in range(12)]
    values = np.array(jackknife)[:, [3, 4]]
    covariance = 11 / 12 * (values - values.mean(axis=0)).T @ (values - values.mean(axis=0))
    residual = image[keep] - design[keep] @ coefficients
    return {"radius_kpc": (index + .5) * .2, "intensity0_MJy_sr": coefficients[0],
            "intensity2_real_MJy_sr": coefficients[3], "intensity2_imag_MJy_sr": -coefficients[4],
            "fraction2_real": coefficients[3] / coefficients[0], "fraction2_imag": -coefficients[4] / coefficients[0],
            "m2_relative_amplitude": float(np.hypot(coefficients[3], coefficients[4]) / coefficients[0]),
            "phase_NE_deg_mod180": float(np.rad2deg(.5 * np.arctan2(coefficients[4], coefficients[3])) % 180),
            "jackknife_I2_real_scatter": float(np.sqrt(covariance[0, 0])), "jackknife_I2_imag_scatter": float(np.sqrt(covariance[1, 1])),
            "occupied_sector_fraction": float(keep.mean()), "pixel_count": int(count.sum()), "design_rank": int(rank), "design_condition": float(singular[0]/singular[-1]),
            "cell_residual_rms_MJy_sr": float(np.sqrt(np.mean(residual**2)))}


def measure(sky, coordinates, valid, image):
    count, values, design = cell_values(sky, coordinates, valid, image)
    rows = [fit_ring(index, count[index], values[index], design[index]) for index in range(len(count))]
    return [row for row in rows if row is not None and row["intensity0_MJy_sr"] > 0]
