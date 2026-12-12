"""Nested source sampling of the same continuous baryonic profiles."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.density_profile import radial_profile, surface_density


def nested_radius(radius, spacing_kpc):
    if not np.isfinite(spacing_kpc) or spacing_kpc <= 0:
        raise ValueError("Source spacing must be positive and finite")
    radius = np.asarray(radius, dtype=float)
    step = float(np.mean(np.diff(radius)))
    ratio = step/spacing_kpc
    count = int(round(ratio))
    if count < 1:
        raise ValueError("Source spacing cannot be coarser than the input")
    if count & (count-1) or not np.isclose(ratio, count, rtol=1e-10, atol=1e-10):
        raise ValueError("Source refinement must use an integer power of two")
    if not np.allclose(np.diff(radius), step, rtol=1e-10, atol=1e-12):
        raise ValueError("The source sampling control requires a uniform input grid")
    fractions = np.arange(count)/count
    fine = (radius[:-1, None]+np.diff(radius)[:, None]*fractions).ravel()
    return np.r_[fine, radius[-1]]


def profile_mass(profile, knots, order=12):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    middle, width = (knots[1:]+knots[:-1])/2, np.diff(knots)/2
    radius = middle[:, None]+width[:, None]*nodes
    integral = np.sum(width[:, None]*weights*2*np.pi*radius*surface_density(radius, profile))
    last, sigma, slope = [profile[key] for key in ("last_radius", "last_surface", "tail_slope")]
    return float(integral+2*np.pi*sigma*(1/slope**2-last/slope))


def profile_check(original, refined, knots):
    probe = np.r_[np.linspace(0., knots[-1], 12001), np.geomspace(knots[-1], 300., 1001)]
    mass = profile_mass(original, knots)
    return {"max_relative_surface_change_through300kpc": float(np.max(abs(surface_density(probe, refined)/surface_density(probe, original)-1))),
            "original_tail_slope": float(original["tail_slope"]), "refined_tail_slope": float(refined["tail_slope"]),
            "relative_total_mass_change": profile_mass(refined, knots)/mass-1,
            "mass_quadrature12_vs24_relative_change": profile_mass(original, knots, 24)/mass-1,
            "mass_method": "Gauss quadrature per original radial cell plus exact exponential tail."}


def sample_monopoles(source, result):
    checks = {}
    for component in ("star", "gas"):
        key = component+"_surface0_msun_pc2"
        original = radial_profile(source["radius_kpc"], source[key]*1e6)
        result[key] = surface_density(result["radius_kpc"], original)/1e6
        reconstructed = radial_profile(result["radius_kpc"], result[key]*1e6)
        checks[component] = profile_check(original, reconstructed, source["radius_kpc"])
    result["gas_hi_surface0_msun_pc2"] = result["gas_surface0_msun_pc2"].copy()
    result["gas_h2_surface0_msun_pc2"] = np.zeros_like(result["radius_kpc"])
    return checks


def sample_stellar_ratio(source, result):
    radius, fine = source["radius_kpc"], result["radius_kpc"]
    ratio = source["star_surface2_msun_pc2"]/source["star_surface0_msun_pc2"]
    original = CubicSpline(radius, ratio, bc_type=((1, 0j), (1, 0j)))
    result["star_surface2_msun_pc2"] = original(fine)*result["star_surface0_msun_pc2"]
    reconstructed = CubicSpline(fine, original(fine), bc_type=((1, 0j), (1, 0j)))
    probe = np.linspace(0., radius[-1], 12001)
    return float(np.max(abs(reconstructed(probe)-original(probe))))


def invariance_guard(checks):
    errors = [checks[key]["max_relative_surface_change_through300kpc"] for key in ("star", "gas")]
    errors += [abs(checks[key]["relative_total_mass_change"]) for key in ("star", "gas")]
    errors += [checks["stellar_ratio_max_absolute_change"]]
    if not np.all(np.isfinite(errors)) or max(errors) > 1e-9:
        raise ValueError("Nested source sampling changed the original continuous source")


def resampled_source(source, spacing_kpc):
    if not np.array_equal(source["gas_hi_surface0_msun_pc2"], source["gas_surface0_msun_pc2"]):
        raise ValueError("This source representation requires the saved HI-only gas source")
    if np.any(source["gas_h2_surface0_msun_pc2"]):
        raise ValueError("This source representation requires zero molecular gas")
    result = source | {"radius_kpc": nested_radius(source["radius_kpc"], spacing_kpc)}
    checks = sample_monopoles(source, result)
    checks["stellar_ratio_max_absolute_change"] = sample_stellar_ratio(source, result)
    invariance_guard(checks)
    result["source_sampling"] = {"spacing_kpc": float(spacing_kpc), "input_nodes": len(source["radius_kpc"]),
                               "derived_nodes": len(result["radius_kpc"]), "invariance": checks,
                               "scope": "Nested samples of unchanged continuous profiles; not new observations. Original CSV and metadata hashes identify provenance, not these derived arrays."}
    return result, checks
