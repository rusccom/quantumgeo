"""Robustness checks for the BW test: clip sensitivity and slope within xi."""

from qwz1d import corr_kernel_1d, region_corr_1d
from bw_convergence import modular_single_particle, block_norms, edge_slope


def profile(L, m, ell, clip):
    kern = corr_kernel_1d(L, m, ell)
    h = modular_single_particle(region_corr_1d(kern, ell), clip=clip)
    return block_norms(h, ell, 1)


def main():
    ell = 24
    for m in (1.0, 1.2, 3.0):
        print(f"m={m}, l={ell}")
        for clip in (1e-12, 1e-14):
            b = profile(4096, m, ell, clip)
            s2, s6 = edge_slope(b, 2), edge_slope(b, 6)
            head = "  ".join(f"{v:6.3f}" for v in b[:10])
            print(f"  clip={clip:.0e}: slope(4 sites)={s2:7.4f} "
                  f"slope(12 sites)={s6:7.4f}\n    b[1..10]: {head}")


if __name__ == "__main__":
    main()
