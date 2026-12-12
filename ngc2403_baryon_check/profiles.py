"""Dense radial-shape variants with explicit empirical normalization."""
import io
import zipfile

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from gqumond_disk_check.density_profile import profile_mass, radial_profile, surface_density
from gqumond_disk_check.profile_audit import global_luminosity
from ngc2403_baryon_check.config import DATA, NAME


def dense_photometry():
    with zipfile.ZipFile(DATA / "SPARC_BulgeDiskDec_LTG.zip") as archive:
        values = np.loadtxt(io.StringIO(archive.read(NAME + ".dens").decode()))
    if np.any(values[:, 2] != 0):
        raise ValueError("This calculation assumes the supplied NGC2403 bulge is zero")
    return {"radius_kpc": values[:, 0], "surface": values[:, 1]}


def luminosity(component):
    profile = radial_profile(component["radius_kpc"], component["surface"])
    return float(profile_mass(profile) * 1e6)


def transfer_record(stars, dense):
    radius, surface = stars["radius_kpc"], stars["surface"]
    raw = PchipInterpolator(dense["radius_kpc"], np.log(dense["surface"]), extrapolate=False)
    values = np.exp(raw(radius))
    mask = np.isfinite(values) & (surface > 1)
    ratio = surface[mask] / values[mask]
    factor = float(np.median(ratio))
    return {"overlap_radius_kpc": radius[mask], "published_to_dense_ratio": ratio,
            "overlap_count": int(mask.sum()), "minimum_faceon_surface_lsun_pc2": 1.,
            "median_factor": factor, "factor_quantiles_05_50_95": np.quantile(ratio, [.05, .5, .95]),
            "fractional_residual_rms": float(np.sqrt(np.mean((factor / ratio - 1)**2))),
            "raw_profile_integral_lsun": luminosity(dense),
            "catalogue_luminosity": global_luminosity(NAME)}


def scaled_dense(dense, factor):
    return {"radius_kpc": dense["radius_kpc"].copy(), "surface": dense["surface"] * factor}


def inner_variant(stars, dense):
    radius, surface = stars["radius_kpc"], stars["surface"]
    raw = PchipInterpolator(dense["radius_kpc"], np.log(dense["surface"]))
    factor = surface[0] / np.exp(raw(radius[0]))
    inner = dense["radius_kpc"] < radius[0]
    return {"radius_kpc": np.r_[dense["radius_kpc"][inner], radius],
            "surface": np.r_[factor * dense["surface"][inner], surface]}


def central_record(component):
    profile = radial_profile(component["radius_kpc"], component["surface"])
    first = float(component["radius_kpc"][0])
    core = quad(lambda r: 2 * np.pi * r * surface_density(r, profile), 0, .16)[0] * 1e6
    unresolved = surface_density(np.linspace(0, first, 501), profile)
    return {"first_input_radius_kpc": first, "luminosity_inside_016_kpc_lsun": core,
            "unresolved_core_fraction": float(quad(lambda r: 2 * np.pi * r * surface_density(r, profile), 0, first)[0] / profile_mass(profile)),
            "central_surface_lsun_pc2": float(surface_density(0, profile)),
            "max_overshoot_inside_first_radius_fraction": float(unresolved.max() / component["surface"][0] - 1)}


def profile_variants(stars):
    dense = dense_photometry()
    audit = transfer_record(stars, dense)
    total_factor = audit["catalogue_luminosity"]["luminosity_lsun"] / luminosity(dense)
    variants = {"baseline": {key: stars[key].copy() for key in ("radius_kpc", "surface")},
                "dense_overlap": scaled_dense(dense, audit["median_factor"]),
                "dense_luminosity": scaled_dense(dense, total_factor),
                "inner_only": inner_variant(stars, dense)}
    audit.update({"total_luminosity_factor": total_factor, "cos_63deg": float(np.cos(np.deg2rad(63))),
                  "dense_first_radius_kpc": float(dense["radius_kpc"][0]),
                  "extra_inner_samples": int(np.sum(dense["radius_kpc"] < stars["radius_kpc"][0])),
                  "variant_luminosities_lsun": {key: luminosity(value) for key, value in variants.items()},
                  "central_profiles": {key: central_record(value) for key, value in variants.items()}})
    return variants, audit
