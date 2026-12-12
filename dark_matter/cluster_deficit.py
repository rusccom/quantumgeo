"""Illustrative dT baryon multipliers at r500 and r2500.

Hydrostatic masses and the adopted gas/star fractions are model-dependent;
this table is not a fit to an observed cluster catalogue.
"""
import numpy as np

G = 6.674e-11
MSUN = 1.989e30
MPC = 3.0857e22
H0 = 70e3 / MPC
RHO_C = 3 * H0 ** 2 / (8 * np.pi * G)
A = 7.433e-11


def r_delta(M, delta):
    return (M / (delta * RHO_C * 4 * np.pi / 3)) ** (1 / 3)


def fractions(M500):
    m = M500 / (1e15 * MSUN)
    f_gas = 0.125 * m ** 0.16
    f_star = 0.008 * m ** (-0.4)
    return f_gas, f_star


def needed_gbar(g_obs):
    return g_obs * g_obs / (A + np.hypot(A, g_obs))


def row(M500_msun):
    M500 = M500_msun * MSUN
    f_gas, f_star = fractions(M500)
    out = []
    for Mfrac, delta, gasfrac in ((1.0, 500, 1.0), (0.55, 2500, 0.75)):
        M = Mfrac * M500
        r = r_delta(M, delta)
        g_obs = G * M / r ** 2
        g_bar = (gasfrac * f_gas + f_star) * g_obs
        out.append((g_obs, needed_gbar(g_obs) / g_bar))
    return f_gas + f_star, out


def main():
    print(f"{'M500':>8} {'f_bar':>6} {'g500/2A':>8} {'mult500':>8} "
          f"{'g2500/2A':>8} {'mult2500':>8}")
    for M in (1e14, 3e14, 1e15):
        fb, ((g5, m5), (g25, m25)) = row(M)
        print(f"{M:8.0e} {fb:6.3f} {g5 / (2 * A):8.2f} {m5:8.2f} "
              f"{g25 / (2 * A):8.2f} {m25:8.2f}")


if __name__ == "__main__":
    main()
