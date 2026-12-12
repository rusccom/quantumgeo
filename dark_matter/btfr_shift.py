"""Archived point-mass bTFR sensitivity table.

This is not a galaxy-sample test. The canonical 95-object measured-velocity
diagnostic is dm_paper/code/run_btfr.py.
"""
import numpy as np

G = 6.674e-11
MSUN = 1.989e30
KPC = 3.0857e19
A0 = 7.433e-11                       # SPARC fit, z=0
HRATIO = np.sqrt(0.3 * 2 ** 3 + 0.7)  # H(z=1)/H0


def v4(M, r, A):
    GM = G * M
    return (GM / r) ** 2 + 2 * A * GM


def inferred_mass(v4_target, r, A):
    """Solve (GM/r)^2 + 2A*GM = v4 for M."""
    squared_acceleration = v4_target / r ** 2
    root = np.sqrt(A * A + squared_acceleration)
    GM = r * r * squared_acceleration / (A + root)
    return GM / G


def main():
    A1 = A0 * HRATIO
    print("TOY POINT-MASS DIAGNOSTIC; do not compare as a fitted bTFR likelihood")
    print(f"H(1)/H0 = {HRATIO:.3f}   ideal dZP = {-np.log10(HRATIO):.3f} dex\n"
          f"{'M_bar':>8} {'r_meas':>7} {'x=gbar/2A':>10} {'dZP_app':>8}")
    for logM in (10.0, 10.5, 11.0):
        M = 10 ** logM * MSUN
        for r_kpc in (5, 8, 12, 20, 40, 100):
            r = r_kpc * KPC
            x = (G * M / r ** 2) / (2 * A0)
            M1 = inferred_mass(v4(M, r, A0), r, A1)
            print(f"{logM:8.1f} {r_kpc:6d}k {x:10.2f} "
                  f"{np.log10(M1 / M):8.3f}")


if __name__ == "__main__":
    main()
