"""Windowed ladder fit on multiprecision spectra: bulk window |eps|<=12
(where the ln(l)/pi^2 density law applies) vs global fit (bends in the tail)."""
import numpy as np
from mpmath import mp, log

from mp_bw import xx_corr

mp.dps = 60


def eps_spectrum(ell):
    from mpmath import eigsy
    nu, _ = eigsy(xx_corr(ell))
    return np.sort(np.array([float(log((1 - v) / v)) for v in nu]))


def slope_in_window(eps, cut):
    e = eps[(eps > 0) & (eps <= cut)]
    k = np.arange(1, len(e) + 1) - 0.5
    return float(np.polyfit(k, e, 1)[0]), len(e)


def main():
    inv, logs = [], []
    for ell in (16, 24, 32, 40):
        eps = eps_spectrum(ell)
        a12, n12 = slope_in_window(eps, 12.0)
        top3 = ", ".join(f"{v:.2f}" for v in eps[-3:])
        print(f"l={ell:3d}  bulk slope={a12:.4f} ({n12} lvls)  "
              f"1/slope={1 / a12:.4f}  top eps: {top3}")
        inv.append(1 / a12)
        logs.append(np.log(ell))
    c = np.polyfit(logs, inv, 1)[0]
    print(f"bulk: 1/slope = {c:.4f}*ln(l)+...  coef*pi^2 = {c * np.pi ** 2:.4f}"
          f"  (predict 1.0)")


if __name__ == "__main__":
    main()
