"""Tsilioukas (arXiv:2611.22731), Chandrasekaran (arXiv:2611.34924), Longo-Palumbo (arXiv:2612.11352)."""
import numpy as np

L_PLANCK_M = 1.616255e-35
H0_SI = 67.4e3 / 3.085677581e22
C_SI = 2.99792458e8
OMEGA_LAMBDA = 0.6847


def observed_desitter_entropy():
    lambda_si = 3.0 * OMEGA_LAMBDA * (H0_SI / C_SI) ** 2
    area_ds = 12.0 * np.pi / lambda_si
    s_ds = area_ds / (4.0 * L_PLANCK_M ** 2)
    return float(lambda_si), float(area_ds), float(s_ds)


def tsilioukas_trace_constant(alpha_over_lpl2, euler_chi=2):
    return float(2.0 * np.pi * alpha_over_lpl2 * euler_chi)


def chandrasekaran_graviton_bound(s_area, q_star=1.0):
    log_d = 1.0 + (s_area * q_star) ** 0.75
    sen_1loop_schwarzschild = - (212.0 / 45.0) * np.log(s_area)
    return {
        "bekenstein_hawking_s": float(s_area),
        "radiative_graviton_log_d_bound": float(log_d),
        "radiative_to_bh_fraction": float(log_d / s_area),
        "sen_chandrasekaran_1loop_log_term": float(sen_1loop_schwarzschild),
    }


def longo_palumbo_sector_shifts():
    sectors = {"U1_abelian": 1.0, "SU2_spin_half_k2": np.sqrt(2.0),
               "SU3_fundamental_large_k": 3.0, "Haagerup_minimal": (3.0 + np.sqrt(13.0)) / 2.0}
    return {name: {"statistical_dim": float(d), "delta_S_gibbs": float(np.log(d))}
            for name, d in sectors.items()}


PAPERS = (
    "arXiv:2611.22731 (Tsilioukas, Nov 17, 2026)",
    "arXiv:2611.34924 (Chandrasekaran, Nov 25, 2026)",
    "arXiv:2612.11352 (Longo & Palumbo, Dec 7, 2026)",
)


def desitter_trace_record(lam_si, area_ds, s_ds):
    return {"lambda_m_minus2": lam_si, "horizon_area_m2": area_ds, "S_dS": s_ds,
            "tsilioukas_topological_constant_at_planck_alpha": tsilioukas_trace_constant(1.0, 2),
            "required_alpha_GB_in_planck_units_to_match_S_dS": float(s_ds / (4.0 * np.pi)),
            "topological_constant_explains_10_122_without_tuning": False}


def run_horizon_algebra_audit():
    lam_si, area_ds, s_ds = observed_desitter_entropy()
    s_bh_solar = 4.0 * np.pi * (2953.25 ** 2) / (4.0 * L_PLANCK_M ** 2)
    return {"papers": list(PAPERS),
            "desitter_observed": desitter_trace_record(lam_si, area_ds, s_ds),
            "null_cone_causal_diamond_desitter": chandrasekaran_graviton_bound(s_ds),
            "null_cone_schwarzschild_solar_mass": chandrasekaran_graviton_bound(s_bh_solar),
            "charged_sector_entropy_shifts": longo_palumbo_sector_shifts()}
