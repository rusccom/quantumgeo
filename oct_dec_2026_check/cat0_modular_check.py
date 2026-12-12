"""Berg-Nikolaev CAT(0) check (Nov 24, 2026), Arias-Fondevila (2611.21739), Casini-Saba (2612.09766)."""
import numpy as np
from scipy.special import k0, k1

from xxz_tomography.geometry.arrival import arrivals, bond_response, unfold, window_trace
from xxz_tomography.geometry.distances import candidate_lengths
from xxz_tomography.geometry.settings import PRIMARY
from xxz_tomography.geometry.storage import load_case

WEIGHTS_ST = ((0.5, 0.5), (0.25, 0.5), (0.2, 0.2), (0.15, 0.85))


def quartet_st_worst(sq, b_idx, c_idx, d_idx):
    ac, bd = sq[c_idx], sq[d_idx - b_idx]
    ab, bc = sq[b_idx], sq[c_idx - b_idx]
    cd, ad = sq[d_idx - c_idx], sq[d_idx]
    best = np.zeros_like(ac, dtype=float)
    for s_val, t_val in WEIGHTS_ST:
        lhs = s_val * (1.0 - s_val) * ac + t_val * (1.0 - t_val) * bd
        rhs = ((1.0 - s_val) * (1.0 - t_val) * ab + s_val * (1.0 - t_val) * bc
               + (1.0 - s_val) * t_val * ad + s_val * t_val * cd)
        best = np.maximum(best, lhs / np.maximum(rhs, 1e-15))
    return best


def cat0_berg_nikolaev_stats(lengths, min_gap=1):
    sq = unfold(lengths) ** 2
    size = len(sq)
    total, failed, worst = 0, 0, 0.0
    for b_idx in range(min_gap, size - 3 * min_gap + 1):
        i1, i2 = np.triu_indices(size - b_idx - 2 * min_gap + 1, min_gap)
        c_idx, d_idx = i1 + b_idx + min_gap, i2 + b_idx + min_gap
        ratios = max(
            quartet_st_worst(sq, b_idx, c_idx, d_idx).max(initial=0.0),
            0.0,
        )
        arr = np.maximum.reduce([
            quartet_st_worst(sq, b_idx, c_idx, d_idx),
            quartet_st_worst(sq, c_idx, b_idx, d_idx),
        ])
        total += len(c_idx) * size
        failed += int(np.count_nonzero(arr > 1.0 + 1e-9)) * size
        worst = max(worst, float(arr.max(initial=ratios)))
    return {"quartets": total // 4, "cat0_st_violations": failed // 4,
            "cat0_st_worst_ratio": worst}


def ring_cat0_case(size, delta):
    data = load_case(size, delta)
    frac, win = PRIMARY
    t_win, trace = window_trace(data["time"], bond_response(data["point_chi"]), (size, delta), win)
    arr, _ = arrivals(t_win, trace, frac, "local")
    cands = candidate_lengths(data["entropy"], arr)
    gap = (size + 7) // 8
    return {"L": size, "delta": delta,
            "chord_control": cat0_berg_nikolaev_stats(cands["chord"], 1),
            "arc_circle": cat0_berg_nikolaev_stats(cands["arc"], 1),
            "entropy_all": cat0_berg_nikolaev_stats(cands["entropy"], 1),
            "entropy_coarse": cat0_berg_nikolaev_stats(cands["entropy"], gap),
            "arrival_coarse": cat0_berg_nikolaev_stats(cands["arrival"], gap)}


def massive_interval_nonlocality(mass_len, n_grid=80):
    xs = (np.arange(n_grid) + 0.5) / n_grid
    dx = np.abs(xs[:, None] - xs[None, :]) + (0.25 / n_grid) * np.eye(n_grid)
    x_mat = k0(mass_len * dx) / (2.0 * np.pi)
    p_mat = -mass_len * k1(mass_len * dx) / (2.0 * np.pi * dx)
    c_sq = -(x_mat @ p_mat) / (n_grid * n_grid)
    vals = np.sort(np.real(np.linalg.eigvals(c_sq)))[::-1]
    off_diag = np.linalg.norm(c_sq - np.diag(np.diag(c_sq))) / np.linalg.norm(c_sq)
    return {"mL": mass_len, "correlator_product_offdiag_ratio": float(off_diag),
            "top_eigenvalue_nu2": float(vals[0])}


def maxwell_dimension_filter():
    return [{"spacetime_D": d, "spatial_d": d - 1,
             "maxwell_stress_trace_factor_4_minus_D": 4 - d,
             "conformal_invariant": d == 4,
             "ball_modular_flow_angular_local": d == 4,
             "radial_wilson_loop_nonlocality": d == 3} for d in (3, 4, 5, 6)]


def run_cat0_and_modular_audit():
    selected = ((24, 0.0), (80, 0.0), (160, 0.0), (20, 0.5), (24, 0.5), (24, 0.8))
    return {"papers": [
                "openai/math Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors (Nov 24, 2026)",
                "arXiv:2611.21739 (Arias & Fondevila, Nov 16, 2026)",
                "arXiv:2612.09766 (Casini & Saba, Dec 6, 2026)"],
            "cat0_berg_nikolaev_tests": [ring_cat0_case(sz, dl) for sz, dl in selected],
            "massive_interval_kernels": [massive_interval_nonlocality(m) for m in (0.05, 0.5, 1.0, 2.0, 3.0)],
            "maxwell_spherical_modular_locality_filter": maxwell_dimension_filter()}
