"""Reduce public THINGS moment-zero images into fixed-geometry annuli."""
import json
import re
import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from gqumond_disk_check.data_loader import DATA, GALAXIES, metadata, read_leroy


def image_data(name):
    stem = name.replace("NGC", "NGC_") + "_NA_MOM0_THINGS.FITS"
    values, header = fits.getdata(DATA / stem, header=True)
    if header["BUNIT"] != "JY/B*M/S":
        raise ValueError("Unexpected integrated flux unit")
    match = re.findall(r"CLEAN BMAJ=\s*(\S+) BMIN=\s*(\S+)", str(header["HISTORY"]))
    beam = np.array(match[-1], dtype=float) * 3600
    return values.squeeze().astype(float), header, beam


def tangent_offsets(header, shape, meta):
    yy, xx = np.indices(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        ra, dec = WCS(header).celestial.pixel_to_world_values(xx, yy)
    dra = np.deg2rad(ra - meta["ra_deg"])
    dec, dec0 = np.deg2rad(dec), np.deg2rad(meta["dec_deg"])
    denominator = np.sin(dec) * np.sin(dec0) + np.cos(dec) * np.cos(dec0) * np.cos(dra)
    east = np.cos(dec) * np.sin(dra) / denominator
    north = (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(dra)) / denominator
    return east, north


def radius_grid(header, shape, meta):
    east, north = tangent_offsets(header, shape, meta)
    pa, inc = np.deg2rad([meta["pa_deg"], meta["inclination_deg"]])
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inc)
    return np.hypot(major, minor) * meta["distance_mpc"] * 1000


def annuli(radius, sigma, width):
    edge = min(radius[0].min(), radius[-1].min(), radius[:, 0].min(), radius[:, -1].min())
    bins = np.arange(0, edge, width)
    index = np.digitize(radius.ravel(), bins) - 1
    mask = (index >= 0) & (index < len(bins) - 1) & np.isfinite(sigma.ravel())
    count = np.bincount(index[mask], minlength=len(bins)-1)
    total = np.bincount(index[mask], sigma.ravel()[mask], minlength=len(count))
    square = np.bincount(index[mask], sigma.ravel()[mask]**2, minlength=len(count))
    signal = np.bincount(index[mask], (sigma.ravel()[mask] != 0), minlength=len(count))
    mean = total / count
    scatter = np.sqrt(np.maximum(0, square / count - mean**2))
    return (bins[:-1] + bins[1:]) / 2, mean, scatter, signal / count


def molecular_profile(name, radius):
    source = read_leroy(name)
    values = source["SigmaH2"].copy()
    available = np.isfinite(values)
    values[~available | source["h2_upper_limit"]] = 0
    return np.interp(radius, source["r"], values, left=values[0], right=0)


def map_profile(name):
    meta = metadata(name)
    values, header, beam = image_data(name)
    radius = radius_grid(header, values.shape, meta)
    kelvin_per_jy = 1.222e6 / ((header["RESTFREQ"] / 1e9)**2 * np.prod(beam))
    sigma = values * kelvin_per_jy * 0.020 * np.cos(np.deg2rad(meta["inclination_deg"])) / 1000
    width = max(0.15, 20 / 206265 * meta["distance_mpc"] * 1000)
    r, hi, scatter, fraction = annuli(radius, sigma, width)
    last = min(len(r), np.flatnonzero(hi > 0.05)[-1] + 4)
    r, hi, scatter, fraction = (item[:last] for item in (r, hi, scatter, fraction))
    h2 = molecular_profile(name, r)
    columns = np.array([r, np.maximum(hi, 0), h2, np.maximum(hi, 0)+h2, scatter, fraction]).T
    keys = "radius_kpc,hi_msun_pc2,h2_msun_pc2,sigma_msun_pc2,azimuth_rms_msun_pc2,signal_fraction"
    np.savetxt(DATA / (name + "_gas.csv"), columns, delimiter=",", header=keys, comments="")
    return profile_summary(name, (r, hi, width), (header, beam, values))


def profile_summary(name, profile, image):
    meta, source = metadata(name), read_leroy(name)
    r, hi, width = profile
    header, beam, values = image
    area = np.pi * np.prod(beam) / (4 * np.log(2))
    pixel_area = abs(header["CDELT1"] * header["CDELT2"]) * 3600**2
    flux = np.nansum(values) * pixel_area / area / 1000
    ratio = np.interp(source["r"], r, hi) / source["SigmaHI"]
    valid = np.isfinite(ratio) & (source["SigmaHI"] > 1)
    return dict(meta, beam_arcsec=beam.tolist(), bin_width_kpc=width,
                outer_radius_kpc=float(r[-1]), annuli=len(r), flux_jy_kms=float(flux),
                total_hi_mass_msun=float(2.356e5 * meta["distance_mpc"]**2 * flux),
                profile_hi_mass_msun=float(np.sum(2*np.pi*r*width*hi)*1e6/1.36),
                last_hi_with_helium_msun_pc2=float(hi[-1]),
                median_inner_hi_ratio_to_leroy=float(np.median(ratio[valid])),
                inner_hi_ratio_range=[float(np.min(ratio[valid])), float(np.max(ratio[valid]))])


def main():
    results = [map_profile(name) for name in GALAXIES]
    (DATA / "map_reduction.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
