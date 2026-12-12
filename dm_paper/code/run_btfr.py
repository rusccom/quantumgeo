"""Finite-radius dT forecast for the published MUSE-DARK II bTFR sample.

The calculation uses the measured circular velocity at the reported 2.0 Re
aperture.  It is an aperture-level diagnostic, not a matched profile likelihood.
"""
from pathlib import Path

import numpy as np
from scipy.integrate import quad

KPC = 3.0857e19
C_KMS = 299792.458
H0_KMS_MPC = 70.0
A0 = 7.433e-11
OMEGA_M = 0.3
OMEGA_L = 0.7
APERTURE_RE = 2.0
DATA = Path(__file__).resolve().parent.parent / "data" / "MUSE_DARK_II_BTFR.tsv"


def expansion_ratio(z):
    return np.sqrt(OMEGA_M * (1 + z) ** 3 + OMEGA_L)


def inverse_expansion(z):
    return 1 / expansion_ratio(z)


def angular_distance_kpc(z):
    if not np.isfinite(z) or z < 0:
        raise ValueError("redshift must be finite and non-negative")
    integral, error = quad(inverse_expansion, 0, z, epsabs=1e-11, epsrel=1e-11)
    if not np.isfinite(integral) or not np.isfinite(error):
        raise RuntimeError("angular-distance integration failed")
    distance = C_KMS / H0_KMS_MPC * integral
    return 1000 * distance / (1 + z)


def radius_kpc(z, re_arcsec):
    return APERTURE_RE * re_arcsec * angular_distance_kpc(z) / 206265


def inferred_gbar(gobs_squared, scale):
    root = np.sqrt(scale * scale + gobs_squared)
    return gobs_squared / (scale + root)


def forecast_row(z, re_arcsec, log_mass, log_velocity):
    values = np.asarray([z, re_arcsec, log_mass, log_velocity], dtype=float)
    if not np.all(np.isfinite(values)) or re_arcsec <= 0:
        raise ValueError("bTFR row must be finite with Re > 0")
    radius = radius_kpc(z, re_arcsec)
    velocity = 10 ** log_velocity * 1000
    gobs = velocity * velocity / (radius * KPC)
    gobs_squared = gobs * gobs
    local = inferred_gbar(gobs_squared, A0)
    evolved = inferred_gbar(gobs_squared, A0 * expansion_ratio(z))
    return z, log_mass, radius, np.log10(evolved / local)


def sample_forecast():
    sample = np.atleast_1d(
        np.genfromtxt(DATA, names=True, delimiter="\t", skip_header=2))
    if not sample.size:
        raise ValueError(f"empty bTFR sample: {DATA}")
    values = sample[["z", "Re_arcsec", "logMbar", "logV2"]].tolist()
    return np.array([forecast_row(*row) for row in values])


def summarize(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[0] == 0 or not np.all(np.isfinite(rows)):
        raise ValueError("forecast rows must be a non-empty finite 2D array")
    shifts = rows[:, 3]
    percentiles = np.percentile(shifts, [16, 50, 84])
    return {"mean": float(np.mean(shifts)), "percentiles": percentiles,
            "fraction_below_m02": float(np.mean(shifts <= -0.2))}


def main():
    rows = sample_forecast()
    result = summarize(rows)
    lo, med, hi = result["percentiles"]
    print(f"MUSE-DARK II galaxies={len(rows)}; measured V(2.0 Re)")
    print(f"predicted dT mass-axis shift: mean={result['mean']:.3f} dex")
    print(f"16/50/84 percentiles: {lo:.3f}, {med:.3f}, {hi:.3f} dex")
    print(f"fraction <= -0.20 dex: {result['fraction_below_m02']:.1%}")
    print("status: sample-level diagnostic; matched profile likelihood still required")
    return result


if __name__ == "__main__":
    main()
