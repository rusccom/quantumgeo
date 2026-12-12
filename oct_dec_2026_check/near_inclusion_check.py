"""openai/math (Oct 5-6, 2026): Near Inclusions Without Small Spatial Embeddings."""
import numpy as np


def pytlik_szwarc_moments(t_param=0.5, cutoff=80):
    ks = np.arange(-cutoff, cutoff + 1)
    ck = (ks == 0).astype(float) + 2.0 * (t_param ** np.abs(ks)) / (1.0 - t_param)
    s0 = float(np.sum(ck))
    s1 = float(np.sum(np.abs(ks) * ck))
    diff_sum = float(np.sum(ck[:, None] * ck[None, :] * np.abs(ks[:, None] - ks[None, :])))
    c_exact = (s0 * s1) * diff_sum
    return {"t": t_param, "S0": s0, "S1": s1, "C_exact": c_exact,
            "C_upper_2S02_S12": 2.0 * (s0 ** 2) * (s1 ** 2)}


def clock_shift_pair(dim):
    omega = np.exp(2j * np.pi / dim)
    clock = np.diag(omega ** np.arange(dim))
    shift = np.roll(np.eye(dim, dtype=np.complex128), 1, axis=0)
    return clock, shift


def exel_loring_winding(u_mat, v_mat):
    grp_comm = u_mat @ v_mat @ u_mat.conj().T @ v_mat.conj().T
    eigvals = np.linalg.eigvals(grp_comm)
    winding = np.sum(np.log(eigvals)) / (2j * np.pi)
    return float(np.real(winding)), float(np.max(np.abs(grp_comm - np.eye(len(u_mat)))))


def min_commuting_perturbation_bound(nu_n):
    return max(0.0, 0.25 * (2.0 - nu_n))


def near_inclusion_row(dim, c_const):
    u_mat, v_mat = clock_shift_pair(dim)
    nu_n = float(np.linalg.norm(u_mat @ v_mat - v_mat @ u_mat, ord=2))
    winding, grp_gap = exel_loring_winding(u_mat, v_mat)
    gamma_upper = c_const * nu_n
    comm_obstruction = min_commuting_perturbation_bound(nu_n)
    return {
        "n": dim,
        "commutator_norm_nu": nu_n,
        "near_inclusion_gap_upper": gamma_upper,
        "exel_loring_winding_kappa": round(winding, 12),
        "group_commutator_dist_to_I": grp_gap,
        "matrix_commuting_distance_lower_bound": comm_obstruction,
    }


def run_near_inclusion_audit():
    moments = pytlik_szwarc_moments()
    dims = (4, 8, 16, 32, 64, 128, 256, 1024)
    rows = [near_inclusion_row(n, moments["C_exact"]) for n in dims]
    return {
        "paper": "openai/math Near-Inclusions-of-von-Neumann-Algebras (Oct 5-6, 2026)",
        "companion": "openai/math Family 290 Bounded-recovery-for-modular-spectral-averages",
        "fourier_moments": moments,
        "sequence": rows,
        "asymptotic_gap_limit": 0.0,
        "persistent_winding_invariant": 1,
    }
