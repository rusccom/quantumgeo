"""Archived standalone mirror of the cluster profile consistency check.

The adopted NFW+baryon construction becomes non-positive and therefore cannot
constrain a fermion or wave-particle mass. The canonical implementation is
dm_paper/code/run_clusters.py.
"""
import numpy as np

G = 6.674e-11
H_PL = 6.626e-34
MSUN = 1.989e30
MPC = 3.0857e22
KG_TO_EV = 1 / 1.783e-36
A = 7.433e-11
M500 = 3e14 * MSUN
R500 = 1.02 * MPC
C500 = 4.0
SIGMA = 750e3


def m_nfw(r):
    x = C500 * r / R500
    return M500 * nfw_shape(x) / nfw_shape(C500)


def nfw_shape(x):
    return np.log1p(x) - x / (1 + x)


def m_bar(r):
    f_gas, f_star = baryon_fractions(M500)
    gas = f_gas * (r / R500) ** 0.4 * m_nfw(r)
    stars = f_star * M500 * (r / R500) ** 0.3
    return gas + stars


def baryon_fractions(mass):
    scaled_mass = mass / (1e15 * MSUN)
    return 0.125 * scaled_mass ** 0.16, 0.008 * scaled_mass ** (-0.4)


def needed_gbar(g_obs):
    return g_obs * g_obs / (A + np.hypot(A, g_obs))


def profile(rs):
    g_obs = G * m_nfw(rs) / rs ** 2
    m_src = rs ** 2 * needed_gbar(g_obs) / G
    return m_src - m_bar(rs)


def tg_min_mass(rho):
    """Tremaine-Gunn: rho <= (g_s/2) m^4 (2 pi sigma^2)^{3/2} / h^3, g_s = 2."""
    if not np.isfinite(rho) or rho <= 0:
        return np.nan
    m4 = rho * H_PL ** 3 / (2 * np.pi * SIGMA ** 2) ** 1.5
    return m4 ** 0.25 * KG_TO_EV


def log_slope(rs, rho):
    slope = np.full_like(rho, np.nan)
    positive = rho > 0
    if np.count_nonzero(positive) >= 2:
        slope[positive] = np.gradient(np.log(rho[positive]), np.log(rs[positive]))
    return slope


def print_rows(rs, mass, rho):
    print(f"{'r/r500':>7} {'M_miss[Msun]':>12} {'rho[kg/m3]':>11} "
          f"{'slope':>6} {'m_TG[eV]':>9}")
    slope = log_slope(rs, rho)
    for i in (2, 8, 16, 26, 38):
        print(f"{rs[i]/R500:7.2f} {mass[i]/MSUN:12.2e} {rho[i]:11.2e} "
              f"{slope[i]:6.2f} {tg_min_mass(rho[i]):9.2f}")


def print_status(rs, mass, rho):
    nonpositive = np.flatnonzero(rho <= 0)
    peak = int(np.argmax(mass))
    drop = 1 - mass[-1] / mass[peak]
    first = rs[nonpositive[0]] / R500 if len(nonpositive) else np.nan
    print(f"\nPROFILE PHYSICAL: {not len(nonpositive)}; first rho<=0={first:.2f} r500; "
          f"cumulative-mass drop={drop:.1%}")


def print_wave_window():
    lam_clu = 0.2 * R500                      # must cluster: core scale
    lam_gal = 100 * 3.0857e19                 # must NOT cluster below this
    m_min = H_PL / (lam_clu * SIGMA) * KG_TO_EV
    m_max = H_PL / (lam_gal * 200e3) * KG_TO_EV
    print(f"conditional de Broglie interval: {m_min:.1e} .. {m_max:.1e} eV")
    print("status: invalid as a particle bound until a positive profile is fitted")


def main():
    rs = np.linspace(0.08, 1.0, 40) * R500
    mass = profile(rs)
    rho = np.gradient(mass, rs) / (4 * np.pi * rs ** 2)
    print_rows(rs, mass, rho)
    print_status(rs, mass, rho)
    print_wave_window()


if __name__ == "__main__":
    main()
