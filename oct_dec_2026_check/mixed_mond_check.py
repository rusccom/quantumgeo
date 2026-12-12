"""Milgrom (Oct 15, 2026, arXiv:2610.21699): Mixed modified-gravity / modified-inertia MOND."""
import numpy as np
from scipy.optimize import minimize_scalar

from dm_paper.code import run_clusters as rc
from dm_paper.code.sparc import build_rar, stacked

MARS_GM = 1.3271244004127942e20
MARS_A = 2.27939186e11
MARS_E = 0.09341233
CENTURY_S = 36525.0 * 86400.0


def mixed_circular_gobs(gbar, a0, eta):
    y = gbar / a0
    rhs = y * ((1.0 + y ** (-2.0)) ** ((1.0 - eta) / 4.0))
    if eta == 0.0:
        return a0 * rhs
    x = np.maximum(rhs, 1e-12)
    for _ in range(18):
        mu_k = (x ** eta) / ((1.0 + x * x) ** (0.5 * eta))
        df_dx = mu_k * (1.0 + eta / (1.0 + x * x))
        x = np.maximum(x - (x * mu_k - rhs) / df_dx, 1e-15)
    return a0 * x


def fit_sparc_eta(gbar, gobs, eta):
    log_go = np.log10(gobs)

    def loss(log_a0):
        pred = mixed_circular_gobs(gbar, 10.0 ** log_a0, eta)
        return float(np.sqrt(np.mean((log_go - np.log10(pred)) ** 2)))

    res = minimize_scalar(loss, bounds=(-11.2, -9.2), method="bounded")
    return float(10.0 ** res.x), float(res.fun)


def mars_gravity_precession(a0, eta):
    n_orb = np.sqrt(MARS_GM / MARS_A ** 3)
    root = np.sqrt(1.0 - MARS_E ** 2)
    coef = -(1.0 - eta) * (a0 ** 2) * MARS_A * (4.0 + MARS_E ** 2) * root
    rate_rad_s = coef / (4.0 * MARS_GM * n_orb)
    return float(rate_rad_s * CENTURY_S * (180.0 / np.pi) * 3.6e6)


def invert_mixed_gbar(g_obs, a0, eta):
    x = g_obs / a0
    lhs = x * ((x ** eta) / ((1.0 + x * x) ** (0.5 * eta))) if eta > 0 else x
    y = np.maximum(lhs, 1e-12)
    for _ in range(18):
        nu_g = (1.0 + y ** (-2.0)) ** ((1.0 - eta) / 4.0)
        d_rhs = nu_g * (1.0 - 0.5 * (1.0 - eta) / (1.0 + y * y))
        y = np.maximum(y - (y * nu_g - lhs) / d_rhs, 1e-15)
    return a0 * y


def cluster_positivity_eta(a0, eta):
    r500, m500 = 1.02 * rc.MPC, 3e14 * rc.MSUN
    rs = np.linspace(0.08, 1.0, 40) * r500
    m_tot = rc.m_nfw(rs, m500, r500)
    f_gas, f_star = rc.baryon_fractions(3e14)
    g_need = invert_mixed_gbar(rc.G * m_tot / (rs ** 2), a0, eta)
    m_bar = f_gas * ((rs / r500) ** 0.4) * m_tot + f_star * m500 * ((rs / r500) ** 0.3)
    m_miss = (rs ** 2) * g_need / rc.G - m_bar
    rho = np.gradient(m_miss, rs) / (4.0 * np.pi * rs ** 2)
    return rc.profile_status(rs / r500, m_miss / rc.MSUN, rho)


def evaluate_eta(gbar, gobs, eta):
    a0_fit, rms_dex = fit_sparc_eta(gbar, gobs, eta)
    clust = cluster_positivity_eta(a0_fit, eta)
    return {"eta": eta, "a0_fit_m_s2": a0_fit, "sparc_log_rms_dex": rms_dex,
            "gravity_sector_mars_precession_mas_cy": mars_gravity_precession(a0_fit, eta),
            "gravity_efe_quadrupole_factor_vs_pure_mg": float(1.0 - eta),
            "cluster_profile_physical": bool(clust["physical"]),
            "cluster_mass_drop_fraction": float(clust["mass_drop"])}


def run_mixed_mond_audit():
    gbar, gobs = stacked(build_rar())
    rows = [evaluate_eta(gbar, gobs, eta) for eta in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return {"paper": "arXiv:2610.21699 (Milgrom, Oct 15, 2026)",
            "sparc_points": int(len(gbar)), "family_scan": rows}
