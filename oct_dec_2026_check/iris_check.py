"""Fröb & Lechner (Dec 2026, arXiv:2612.05431): IRIS comparison region on XXZ states."""
import numpy as np

from xxz_tomography.tomography import fit_profile, modular_full
from xxz_tomography.xxz import bond_ops_open, ground_state, reduced_rho


def gibbs_from_bonds(beta, ops):
    ham = sum(coef * op for coef, op in zip(beta, ops))
    vals, vecs = np.linalg.eigh(ham)
    weights = np.exp(-(vals - vals.min()))
    weights /= weights.sum()
    return (vecs * weights) @ vecs.conj().T


def neyman_pearson_point(rho1, rho2, slope):
    vals, vecs = np.linalg.eigh(rho1 - slope * rho2)
    mask = (vals > 1e-13).astype(float) + 0.5 * (np.abs(vals) <= 1e-13)
    proj = (vecs * mask) @ vecs.conj().T
    return float(np.real(np.trace(rho1 @ proj))), float(np.real(np.trace(rho2 @ proj)))


def hockey_stick(rho1, rho2, gamma):
    vals = np.linalg.eigvalsh(rho1 - gamma * rho2)
    return float(np.sum(vals[vals > 0.0]))


def iris_frenkel_entropy(rho1, rho2):
    u_grid = np.linspace(0.0, 30.0, 1600)
    gammas = np.exp(u_grid)
    fwd = np.array([hockey_stick(rho1, rho2, g) for g in gammas])
    rev = np.array([hockey_stick(rho2, rho1, g) / g for g in gammas])
    return float(np.trapezoid(fwd + rev, u_grid))


def direct_relative_entropy(rho1, rho2, floor=1e-13):
    w1, v1 = np.linalg.eigh(rho1)
    w2, v2 = np.linalg.eigh(rho2)
    log1 = (v1 * np.log(np.clip(w1, floor, None))) @ v1.conj().T
    log2 = (v2 * np.log(np.clip(w2, floor, None))) @ v2.conj().T
    return float(np.real(np.trace(rho1 @ (log1 - log2))))


def iris_hausdorff_to_diagonal(rho1, rho2):
    slopes = np.geomspace(1e-3, 1e3, 121)
    pts = np.array([neyman_pearson_point(rho1, rho2, s) for s in slopes])
    perp = np.abs(pts[:, 0] - pts[:, 1]) / np.sqrt(2.0)
    return float(np.max(perp)), float(hockey_stick(rho1, rho2, 1.0))


def evaluate_xxz_case(size, block, delta):
    rho = reduced_rho(ground_state(size, delta), size, block)
    ops = bond_ops_open(block, delta)
    beta, mod_resid = fit_profile(modular_full(rho), ops)
    sigma = gibbs_from_bonds(beta, ops)
    s_iris = iris_frenkel_entropy(rho, sigma)
    s_araki = direct_relative_entropy(rho, sigma)
    d_haus, tv_dist = iris_hausdorff_to_diagonal(rho, sigma)
    rel_err = abs(s_iris - s_araki) / max(s_araki, 1e-15)
    return {"L": size, "ell": block, "delta": delta, "modular_quotient_residual": float(mod_resid),
            "araki_relative_entropy": s_araki, "iris_integral_relative_entropy": s_iris,
            "iris_araki_rel_diff": rel_err, "iris_hausdorff_from_diagonal": d_haus,
            "total_variation_distance": tv_dist}


def run_iris_audit():
    rows = [evaluate_xxz_case(size, 6, delta) for delta in (0.0, 0.5, 0.8) for size in (12, 16, 20)]
    max_err = max(r["iris_araki_rel_diff"] for r in rows)
    return {"paper": "arXiv:2612.05431 (Dec 3, 2026)", "cases": rows,
            "max_frenkel_iris_relative_error": max_err}
