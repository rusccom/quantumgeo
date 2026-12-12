"""Compare one pair of lattice wave packets with a continuum target at finite sizes."""
from mpmath import eigsy, log as mplog, matrix, mp, mpf, pi as mppi, sin as mpsin
import numpy as np

mp.dps = 95


def xx_corr_mp(n_sites):
    mat = matrix(n_sites, n_sites)
    half = mpf(1) / 2
    for i in range(n_sites):
        mat[i, i] = half
        for j in range(i + 1, n_sites):
            d_ij = i - j
            val = mpsin(mppi * d_ij / 2) / (mppi * d_ij)
            mat[i, j] = mat[j, i] = val
    return mat


def xx_corr_np(n_sites):
    idx = np.arange(n_sites)
    diff = idx[:, None] - idx[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(diff == 0, 0.5, np.sin(0.5 * np.pi * diff) / (np.pi * diff))


def modular_unitary_mp(n_sites, t_mod):
    nu_vals, eig_v = eigsy(xx_corr_mp(n_sites))
    eps = np.array([float(mplog((1 - nu_vals[k]) / nu_vals[k])) for k in range(n_sites)])
    vecs = np.array([[float(eig_v[i, k]) for k in range(n_sites)] for i in range(n_sites)])
    ph = np.exp(-1j * t_mod * eps)
    return (vecs * ph) @ vecs.T, float(nu_vals[0])


def wavepacket_branch(xs, phase_slope):
    env = np.exp(-((xs - 0.5) ** 2) / (2.0 * (0.14 ** 2))) * xs * (1.0 - xs)
    return env * np.exp(1j * phase_slope * (xs - 0.5))


def continuum_bw_branch(x_grid, t_shifted, phase_slope):
    u_shift = np.log(x_grid / (1.0 - x_grid)) - 2.0 * np.pi * t_shifted
    x_shift = 1.0 / (1.0 + np.exp(-u_shift))
    jac = np.sqrt((x_shift * (1.0 - x_shift)) / (x_grid * (1.0 - x_grid)))
    return jac * wavepacket_branch(x_shift, phase_slope)


def kogut_susskind_embed(psi_r, psi_l):
    n_cells = psi_r.shape[0]
    signs = (-1.0) ** np.arange(n_cells)
    vec = np.empty(2 * n_cells, dtype=np.complex128)
    vec[0::2] = signs * (psi_r + psi_l) / np.sqrt(2.0 * n_cells)
    vec[1::2] = signs * 1j * (psi_r - psi_l) / np.sqrt(2.0 * n_cells)
    return vec


def kogut_susskind_project(vec_lat):
    n_cells = vec_lat.shape[0] // 2
    signs = (-1.0) ** np.arange(n_cells)
    scale = np.sqrt(0.5 * n_cells)
    rec_r = scale * signs * (vec_lat[0::2] - 1j * vec_lat[1::2])
    rec_l = scale * signs * (vec_lat[0::2] + 1j * vec_lat[1::2])
    return rec_r, rec_l


def spinor_rel_error(evolved_lat, targets):
    rec_r, rec_l = kogut_susskind_project(evolved_lat)
    num = np.linalg.norm(rec_r - targets[0]) ** 2 + np.linalg.norm(rec_l - targets[1]) ** 2
    den = np.linalg.norm(targets[0]) ** 2 + np.linalg.norm(targets[1]) ** 2
    return float(np.sqrt(num / den))


def float64_spinor_error(corr_np, t_mod, vec_lat, targets):
    nu, vecs = np.linalg.eigh(corr_np)
    nu_s = np.clip(nu, 1e-15, 1.0 - 1.0e-15)
    ph = np.exp(-1j * t_mod * np.log((1.0 - nu_s) / nu_s))
    evolved = (vecs * ph) @ (vecs.T @ vec_lat)
    return spinor_rel_error(evolved, targets)


def chiral_vs_continuum_case(n_sites, t_mod=0.18):
    cells = np.arange(n_sites // 2)
    xs = (2.0 * cells + 1.5) / (n_sites + 1.0)
    psi_r = wavepacket_branch(xs, 2.0 * np.pi)
    psi_l = wavepacket_branch(xs, -1.5 * np.pi)
    vec_lat = kogut_susskind_embed(psi_r, psi_l)
    chk_r, chk_l = kogut_susskind_project(vec_lat)
    iso_err = float(max(np.linalg.norm(chk_r - psi_r), np.linalg.norm(chk_l - psi_l)))
    targets = (continuum_bw_branch(xs, t_mod, 2.0 * np.pi),
               continuum_bw_branch(xs, -t_mod, -1.5 * np.pi))
    u_mp, nu_min = modular_unitary_mp(n_sites, t_mod)
    corr_np = xx_corr_np(n_sites)
    psi_0 = wavepacket_branch((np.arange(n_sites) + 1.0) / (n_sites + 1.0), 0.0)
    naive_occ = float(np.real(np.vdot(psi_0, corr_np @ psi_0) / np.vdot(psi_0, psi_0)))
    return {"n_sites": n_sites, "nu_min_mp95": nu_min, "staggered_isometry_defect": iso_err,
            "naive_k0_embedding_occupation": naive_occ,
            "exact_mp95_dirac_spinor_L2_error": spinor_rel_error(u_mp @ vec_lat, targets),
            "float64_clipped_spinor_L2_error": float64_spinor_error(corr_np, t_mod, vec_lat, targets)}


def run_chiral_fermion_limit():
    sizes = (12, 16, 24, 32, 48, 64)
    rows = [chiral_vs_continuum_case(n, 0.18) for n in sizes]
    errs = [r["exact_mp95_dirac_spinor_L2_error"] for r in rows[2:]]
    exp_fit = float(np.polyfit(np.log(sizes[2:]), np.log(errs), 1)[0])
    return {
        "scope": "Finite-size evidence for one spinor. General convergence remains open.",
        "modular_time": 0.18,
        "time_sensitivity_at_64": [
            {"time": t, "relative_L2": chiral_vs_continuum_case(64, t)["exact_mp95_dirac_spinor_L2_error"]}
            for t in (0.10, 0.30, 0.50)
        ],
        "scaling_sequence": rows,
        "power_law_convergence_exponent": exp_fit,
        "naive_k0_occupation_above_0_999": rows[-1]["naive_k0_embedding_occupation"] > 0.999,
        "passes_finite_size_thresholds": (
            exp_fit < -0.95 and rows[-1]["exact_mp95_dirac_spinor_L2_error"] < 0.12
        ),
    }
