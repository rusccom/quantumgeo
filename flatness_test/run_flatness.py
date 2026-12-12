"""Modular-energy concentration diagnostic for two-dimensional QWZ regions.

It tests sqrt(C_E)/S ~ ell^(-1/2).  This is a relative fluctuation of the
modular Hamiltonian, not flatness of the eigenvalue spectrum of rho_A and not,
by itself, a derivation of classical geometry.
"""
import numpy as np

from qwz import corr_kernel, region_corr


def spectrum_stats(C):
    """Free-fermion S and capacity from single-particle occupations nu."""
    nu = np.clip(np.linalg.eigvalsh(C).real, 1e-12, 1 - 1e-12)
    S = float(np.sum(-nu * np.log(nu) - (1 - nu) * np.log(1 - nu)))
    eps = np.log(nu / (1 - nu))
    CE = float(np.sum(eps ** 2 * nu * (1 - nu)))
    return S, CE


def concentration_ratio(entropy, capacity):
    if not np.isfinite(entropy) or not np.isfinite(capacity):
        raise FloatingPointError("entropy and capacity must be finite")
    if entropy <= 0 or capacity < 0:
        raise ValueError("entropy must be positive and capacity non-negative")
    return np.sqrt(capacity) / entropy


def scan(L, m, ells):
    kern = corr_kernel(L, m)
    rows = []
    for ell in ells:
        S, CE = spectrum_stats(region_corr(kern, ell))
        rows.append((ell, S, CE, concentration_ratio(S, CE)))
    return rows


def fit_slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.size < 2 or xs.shape != ys.shape or np.any(xs <= 0) or np.any(ys <= 0):
        raise ValueError("slope fit requires matching positive arrays of length >= 2")
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        raise ValueError("slope fit inputs must be finite")
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def report(L, m, ells):
    rows = scan(L, m, ells)
    print(f"QWZ m={m} on {L}x{L} torus (gapped, " +
          ("trivial band)" if abs(m) > 2 else "Chern band)"))
    for ell, S, CE, r in rows:
        print(f"  l={ell:2d}  S={S:9.4f}  C_E={CE:9.4f}  sqrt(C_E)/S={r:.4f}")
    ls = [r[0] for r in rows]
    sl = (fit_slope(ls, [r[1] for r in rows]), fit_slope(ls, [r[2] for r in rows]),
          fit_slope(ls, [r[3] for r in rows]))
    print(f"  slopes: S~l^{sl[0]:.3f}  C_E~l^{sl[1]:.3f}  "
          f"sqrt(C_E)/S~l^{sl[2]:.3f}"
          f"   (LLN predicts 1, 1, -0.5)")


if __name__ == "__main__":
    ells = (4, 6, 8, 10, 12, 14, 16)
    report(48, 3.0, ells)
    report(48, 1.0, ells)
