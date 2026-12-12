"""Nested subalgebras of a single five-qubit system with state-preserving expectations."""
import numpy as np
import sympy as sp

from oct_dec_2026_check.iris_check import direct_relative_entropy, neyman_pearson_point


def symbolic_resolvent_boundary_limits():
    t_sym, z_re = sp.symbols("t z_re", real=True)
    z_im = sp.symbols("z_im", positive=True)
    phi_z = 1 / (sp.log(t_sym / (1 - t_sym)) - (z_re + sp.I * z_im))
    lim0 = sp.limit(phi_z, t_sym, 0, dir="+")
    lim1 = sp.limit(phi_z, t_sym, 1, dir="-")
    return {"limit_0_plus": str(lim0), "limit_1_minus": str(lim1),
            "vanishes_at_ends": bool(lim0 == 0 and lim1 == 0)}


def kron_list(mats):
    out = mats[0]
    for mat in mats[1:]:
        out = np.kron(out, mat)
    return out


def local_state_pair(idx, rng):
    raw_w = np.array([[0.65 + 0.05 * idx, 0.12 - 0.04j], [0.12 + 0.04j, 0.35 - 0.05 * idx]])
    w_loc = raw_w / np.real(np.trace(raw_w))
    pert = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    vals, vecs = np.linalg.eigh(w_loc + 0.18 * (pert + pert.conj().T))
    p_loc = (vecs * np.clip(vals, 0.08, None)) @ vecs.conj().T
    return w_loc, p_loc / np.real(np.trace(p_loc))


def make_faithful_chain_states(n_qubits):
    rng = np.random.default_rng(20261210)
    pairs = [local_state_pair(idx, rng) for idx in range(n_qubits)]
    factors_w = [pair[0] for pair in pairs]
    rho_p = kron_list([pair[1] for pair in pairs])
    z2 = np.kron(np.diag([1.0, -1.0]), np.diag([1.0, -1.0]))
    op = np.kron(z2, np.eye(1 << (n_qubits - 2)))
    coupled = 0.88 * rho_p + 0.12 * (op @ rho_p @ op)
    return factors_w, coupled / np.real(np.trace(coupled))


def apply_expectation_state(rho_full, omega_tail, k_keep, n_total):
    dim_k, dim_t = 1 << k_keep, 1 << (n_total - k_keep)
    reduced = np.einsum("iajb,ab->ij", rho_full.reshape(dim_k, dim_t, dim_k, dim_t), np.eye(dim_t))
    if k_keep == n_total:
        return reduced, reduced
    return reduced, np.kron(reduced, kron_list(omega_tail))


def invert_psd(mat):
    vals, vecs = np.linalg.eigh(mat)
    return (vecs / vals) @ vecs.conj().T


def conditional_expectation_op(x_full, omega_tail, k_keep, n_total):
    if k_keep == n_total:
        return x_full, x_full
    dim_k, dim_t = 1 << k_keep, 1 << (n_total - k_keep)
    x_ek = np.einsum("iajb,ba->ij", x_full.reshape(dim_k, dim_t, dim_k, dim_t), omega_tail)
    return x_ek, np.kron(x_ek, np.eye(dim_t))


def gns_modular_embedding_check(factors_w, k_keep):
    n_tot = len(factors_w)
    om_f, om_k = kron_list(factors_w), kron_list(factors_w[:k_keep])
    om_t = kron_list(factors_w[k_keep:]) if k_keep < n_tot else np.array([[1.0]])
    rng = np.random.default_rng(100 + k_keep)
    x_f = rng.normal(size=om_f.shape) + 1j * rng.normal(size=om_f.shape)
    x_ek, x_pr = conditional_expectation_op(x_f, om_t, k_keep, n_tot)
    inv_f, inv_k = invert_psd(om_f), invert_psd(om_k)
    d_pr = om_f @ x_pr @ inv_f
    sub_d = om_k @ x_ek @ inv_k
    pr_d = np.kron(sub_d, np.eye(1 << (n_tot - k_keep))) if k_keep < n_tot else sub_d
    q_k = float(np.real(np.trace(om_k @ x_ek.conj().T @ sub_d)))
    q_lift = float(np.real(np.trace(om_f @ x_pr.conj().T @ d_pr)))
    return float(np.linalg.norm(d_pr - pr_d) / np.linalg.norm(d_pr)), abs(q_k - q_lift), 1 << (2 * k_keep)


def hausdorff_iris_gap(phi_k, omega_k, phi_full, omega_full):
    slopes = np.geomspace(1e-2, 1e2, 81)
    pts_k = np.array([neyman_pearson_point(phi_k, omega_k, s) for s in slopes])
    pts_n = np.array([neyman_pearson_point(phi_full, omega_full, s) for s in slopes])
    d_kn = max(float(np.min(np.linalg.norm(pts_n - pt, axis=1))) for pt in pts_k)
    d_nk = max(float(np.min(np.linalg.norm(pts_k - pt, axis=1))) for pt in pts_n)
    return max(d_kn, d_nk)


def modular_flow_and_iris_step(factors_w, phi_full, k_keep):
    n_tot = len(factors_w)
    om_f, om_k = kron_list(factors_w), kron_list(factors_w[:k_keep])
    phi_k, phi_ek = apply_expectation_state(phi_full, factors_w[k_keep:], k_keep, n_tot)
    s_tot = direct_relative_entropy(phi_full, om_f)
    s_loss = direct_relative_entropy(phi_full, phi_ek)
    s_sub = direct_relative_entropy(phi_k, om_k)
    comm_err, form_err, gns_dim = gns_modular_embedding_check(factors_w, k_keep)
    return {"subalgebra_qubits_k": k_keep, "gns_hilbert_dim": gns_dim,
            "takesaki_commutation_error": comm_err, "mosco_form_isometry_error": form_err,
            "iris_hausdorff_to_limit": hausdorff_iris_gap(phi_k, om_k, phi_full, om_f),
            "araki_subalgebra_S": s_sub, "araki_coarse_graining_defect": s_loss,
            "chain_rule_identity_error": abs(s_tot - (s_loss + s_sub))}


def run_finite_chain():
    factors_w, phi_full = make_faithful_chain_states(5)
    steps = [modular_flow_and_iris_step(factors_w, phi_full, k) for k in range(1, 6)]
    gaps = [step["iris_hausdorff_to_limit"] for step in steps]
    return {"scope": "Five qubits and 81 sampled slopes. The final subalgebra is the full system.",
            "symbolic_resolvent_lemma": symbolic_resolvent_boundary_limits(),
            "nested_gns_exhaustion": steps,
            "max_takesaki_commutation_error": max(s["takesaki_commutation_error"] for s in steps),
            "max_araki_chain_rule_error": max(s["chain_rule_identity_error"] for s in steps),
            "sampled_gaps_nonincreasing": all(b <= a + 1e-13 for a, b in zip(gaps, gaps[1:])),
            "full_system_gap_below_1e_13": gaps[-1] < 1e-13}
