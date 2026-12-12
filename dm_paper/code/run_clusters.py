"""Illustrative cluster multipliers and a missing-profile consistency check.

Tremaine-Gunn and de Broglie values are conditional diagnostics only because
the adopted cumulative missing-mass profile fails positivity.
"""
import numpy as np

G = 6.674e-11
H_PL = 6.626e-34
MSUN = 1.989e30
MPC = 3.0857e22
KG_TO_EV = 1 / 1.783e-36
A = 7.433e-11
RHO_C = 3 * (70e3 / MPC) ** 2 / (8 * np.pi * G)
SIGMA = 750e3


def baryon_fractions(M500_msun):
    m = M500_msun / 1e15
    return 0.125 * m ** 0.16, 0.008 * m ** (-0.4)


def needed_gbar(g_obs):
    return g_obs * g_obs / (A + np.hypot(A, g_obs))


def multipliers(M500_msun):
    M500 = M500_msun * MSUN
    f_gas, f_star = baryon_fractions(M500_msun)
    out = []
    for Mfrac, delta, gasf in ((1.0, 500, 1.0), (0.55, 2500, 0.75)):
        Md = Mfrac * M500
        r = (Md / (delta * RHO_C * 4 * np.pi / 3)) ** (1 / 3)
        g_obs = G * Md / r ** 2
        out.append(needed_gbar(g_obs) / ((gasf * f_gas + f_star) * g_obs))
    return out


def m_nfw(r, M500, R500, c=4.0):
    x = c * r / R500
    return M500 * nfw_shape(x) / nfw_shape(c)


def nfw_shape(x):
    return np.log1p(x) - x / (1 + x)


def component_profile(M500_msun=3e14, R500=1.02 * MPC, n=40):
    M500 = M500_msun * MSUN
    rs = np.linspace(0.08, 1.0, n) * R500
    m_total = m_nfw(rs, M500, R500)
    f_gas, f_star = baryon_fractions(M500_msun)
    g_obs = G * m_total / rs ** 2
    m_bar = f_gas * (rs / R500) ** 0.4 * m_total
    m_bar += f_star * M500 * (rs / R500) ** 0.3
    m_miss = rs ** 2 * needed_gbar(g_obs) / G - m_bar
    rho = np.gradient(m_miss, rs) / (4 * np.pi * rs ** 2)
    return rs / R500, m_miss / MSUN, rho


def tg_min_mass(rho):
    if not np.isfinite(rho) or rho <= 0:
        return np.nan
    m4 = rho * H_PL ** 3 / (2 * np.pi * SIGMA ** 2) ** 1.5
    return m4 ** 0.25 * KG_TO_EV


def profile_status(x, mass, rho):
    peak = int(np.argmax(mass))
    nonpositive = np.flatnonzero(rho <= 0)
    first = float(x[nonpositive[0]]) if len(nonpositive) else np.nan
    drop = max(0.0, 1 - mass[-1] / mass[peak])
    return {"physical": not len(nonpositive), "first_negative": first,
            "peak_radius": float(x[peak]), "mass_drop": float(drop)}


def wave_window():
    """Heuristic de Broglie interval, not a particle constraint."""
    m_min = H_PL / (0.2 * 1.02 * MPC * SIGMA) * KG_TO_EV
    m_max = H_PL / (100 * 3.0857e19 * 200e3) * KG_TO_EV
    return m_min, m_max


def main():
    print("M500      mult(r500)  mult(r2500)")
    for M in (1e14, 3e14, 1e15):
        m5, m25 = multipliers(M)
        print(f"{M:8.0e}  {m5:9.2f}  {m25:10.2f}")
    x, Mm, rho = component_profile()
    status = profile_status(x, Mm, rho)
    i = 2
    print(f"conditional inner-point TG value: r={x[i]:.2f} r500, "
          f"m_min={tg_min_mass(rho[i]):.2f} eV (not a valid constraint)")
    print(f"physical cumulative profile: {status['physical']}  first rho<0: "
          f"{status['first_negative']:.2f} r500  mass drop={status['mass_drop']:.1%}")
    lo, hi = wave_window()
    print(f"heuristic de Broglie interval: {lo:.1e} .. {hi:.1e} eV")
    return {"mult500_3e14": multipliers(3e14)[0], "tg": tg_min_mass(rho[2]),
            "wave": (lo, hi), "profile_physical": status["physical"],
            "mass_drop": status["mass_drop"]}


if __name__ == "__main__":
    main()
