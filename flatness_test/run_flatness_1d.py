"""One-dimensional comparison for the modular-energy concentration ratio.

The ratio stays constant in the gapped chain and decays only logarithmically
at criticality.  This model comparison is not a no-go theorem for d=1 geometry.
"""

from qwz1d import corr_kernel_1d, region_corr_1d
from run_flatness import concentration_ratio, fit_slope, spectrum_stats


def scan_1d(L, m, ells):
    kern = corr_kernel_1d(L, m, max(ells))
    rows = []
    for ell in ells:
        S, CE = spectrum_stats(region_corr_1d(kern, ell))
        rows.append((ell, S, CE, concentration_ratio(S, CE)))
    return rows


def report_1d(L, m, ells, label):
    rows = scan_1d(L, m, ells)
    print(f"1D Dirac chain m={m} on L={L} ring ({label})")
    for ell, S, CE, r in rows:
        print(f"  l={ell:4d}  S={S:8.4f}  C_E={CE:8.4f}  sqrt(C_E)/S={r:.4f}")
    ls = [r[0] for r in rows]
    slope_s = fit_slope(ls, [row[1] for row in rows])
    slope_ratio = fit_slope(ls, [row[3] for row in rows])
    print(f"  slopes: S~l^{slope_s:.3f}  "
          f"sqrt(C_E)/S~l^{slope_ratio:.3f}"
          f"   (2D reference ratio slope was -0.49)")


if __name__ == "__main__":
    ells = (8, 16, 32, 64, 128, 256, 512)
    report_1d(4096, 3.0, ells, "gapped")
    report_1d(4096, 1.0, ells, "critical")
