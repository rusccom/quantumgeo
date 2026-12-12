"""Numerical content of the crux lemma (spectral control near nu=0,1):
critical-chain single-particle entanglement energies eps_k = ln((1-nu)/nu)
should be uniformly spaced with density ~ ln(l): 1/slope linear in ln(l)."""
import numpy as np

from qwz1d import corr_kernel_1d, region_corr_1d


def entanglement_energies(kern, ell, cut=20.0):
    nu = np.linalg.eigvalsh(region_corr_1d(kern, ell)).real
    nu = np.clip(nu, 1e-15, 1 - 1e-15)
    eps = np.log((1 - nu) / nu)
    eps = np.sort(eps[np.abs(eps) <= cut])
    return eps[eps > 0]


def level_slope(eps):
    """Fit eps_k ~ a*(k - 1/2): uniform ladder slope."""
    k = np.arange(1, len(eps) + 1) - 0.5
    return float(np.polyfit(k, eps, 1)[0])


def main():
    ells = (32, 64, 128, 256, 512)
    kern = corr_kernel_1d(4096, 1.0, max(ells))
    inv_slopes, logs = [], []
    for ell in ells:
        eps = entanglement_energies(kern, ell)
        a = level_slope(eps)
        inv_slopes.append(1 / a)
        logs.append(np.log(ell))
        print(f"l={ell:4d}  levels in window={len(eps):3d}  slope={a:.4f}  "
              f"1/slope={1 / a:.4f}")
    coef = np.polyfit(logs, inv_slopes, 1)
    print(f"fit: 1/slope = {coef[0]:.4f}*ln(l) + {coef[1]:.4f}")
    print(f"coef*pi^2 = {coef[0] * np.pi ** 2:.4f}  (ladder density ~ ln l confirmed"
          f" if stable; CFT predicts coef = 1/pi^2 = {1 / np.pi ** 2:.4f} or 2x)")


if __name__ == "__main__":
    main()
