"""One declared mass normalization and a smooth measured-source m=2 model."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

from gqumond_disk_check.density_profile import profile_mass, radial_profile, surface_density
from gqumond_disk_check.inclination_profiles import direct_profile
from gqumond_disk_check.synthetic_reprojection import reprojected_component


def axisymmetric_profiles(data, inclination):
    parameters = data["parameters"]
    distance = parameters["d"]
    ratio = np.cos(np.deg2rad(inclination)) / np.cos(np.deg2rad(data["metadata"]["inclination_deg"]))
    star = reprojected_component(data["data"]["stars"], ratio)
    star = radial_profile(star["radius_kpc"], star["surface"])
    gas = direct_profile("NGC2403", inclination)
    gas = radial_profile(gas["radius_kpc"], gas["hi_msun_pc2"])
    radius = np.arange(0., 60.0001, .025)
    star_surface = surface_density(radius / distance, star) * parameters["ml"]
    gas_raw = surface_density(radius / distance, gas) * parameters["hi"]
    gas_smooth = np.exp(gaussian_filter1d(np.log(gas_raw), .25 / .025, mode="mirror"))
    gas_mass = profile_mass(gas) * 1e6 * distance**2 * parameters["hi"]
    normalization = gas_mass / (2*np.pi*np.trapezoid(radius * gas_smooth, radius) * 1e6)
    return {"radius": radius, "star": star_surface, "gas": gas_smooth * normalization, "gas_raw": gas_raw,
            "star_mass_msun": profile_mass(star) * 1e6 * distance**2 * parameters["ml"], "gas_mass_msun": gas_mass,
            "gas_smoothing_mass_normalization": float(normalization), "inclination_deg": inclination}


def smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value**3 * (10 - 15 * value + 6 * value**2)


def chosen_ratio(rows, radius, width=.3):
    use = [row for row in rows if .3 <= row["radius_kpc"] <= 8.5 and row["occupied_sector_fraction"] >= .75 and row["intensity0_MJy_sr"] >= .01]
    support = min(8.5, max(row["radius_kpc"] for row in use))
    r = np.array([row["radius_kpc"] for row in use])
    real = np.interp(radius, r, [row["fraction2_real"] for row in use])
    imag = np.interp(radius, r, [row["fraction2_imag"] for row in use])
    ratio = gaussian_filter1d(real, width/.025) + 1j*gaussian_filter1d(imag, width/.025)
    inner = np.clip(radius / r[0], 0., 1.)
    ratio *= inner**2 * (6 - 8 * inner + 3 * inner**2)
    ratio *= 1 - smoothstep((radius - max(support - 1.5, .5)) / 1.5)
    maximum = float(np.max(np.abs(ratio)))
    scale = min(1., .95 / maximum) if maximum > 0 else 1.
    return ratio * scale, {"radial_gaussian_sigma_kpc": width, "inner_regularizer_scale_kpc": float(r[0]),
                           "inner_regularizer": "6x^2-8x^3+3x^4 for x=R/first_measured_radius below1; equals1 above; C2 and O(R^2).",
                           "outer_taper_start_kpc": max(support-1.5, .5), "outer_taper_end_kpc": support,
                           "amplitude_before_positivity_scale": maximum, "global_positivity_scale": scale,
                           "max_chosen_fraction2": float(np.max(np.abs(ratio * scale))), "reliable_ring_count": len(use)}


def source_table(data, rows, inclination, width=.3):
    base = axisymmetric_profiles(data, inclination)
    radius = base["radius"]
    ratio, choice = chosen_ratio(rows, radius, width)
    keep = radius <= 30.
    table = {"radius_kpc": radius[keep], "star_surface0_msun_pc2": base["star"][keep],
             "star_surface2_real_msun_pc2": (base["star"] * ratio.real)[keep],
             "star_surface2_imag_msun_pc2": (base["star"] * ratio.imag)[keep],
             "gas_surface0_msun_pc2": base["gas"][keep], "gas_hi_surface0_msun_pc2": base["gas"][keep],
             "gas_h2_surface0_msun_pc2": np.zeros(keep.sum()), "gas_raw_surface0_msun_pc2": base["gas_raw"][keep]}
    gradient = CubicSpline(radius, np.log(base["gas"])).derivative()
    chosen = (radius >= .5) & (radius <= 16)
    pressure = 12**2 * (gradient(radius, 1) + 3 * gradient(radius) / np.maximum(radius, 1e-6))
    mass = {key: value for key, value in base.items() if np.ndim(value) == 0}
    return table, mass | {"m2_choice": choice, "gas_cs12_kappa2_pressure_min_kms2_kpc2": float(pressure[chosen].min()),
                          "gas_cs12_kappa2_pressure_max_kms2_kpc2": float(pressure[chosen].max())}
