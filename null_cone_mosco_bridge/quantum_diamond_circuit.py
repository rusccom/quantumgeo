"""14-qubit quantum circuit for Page-Wootters modular boost + null-cone Raychaudhuri clock."""
import numpy as np

RAD_MODES = ((2, 1), (2, 2), (2, 4), (3, 2), (3, 4), (4, 3), (5, 4))


def integer_focusing_shifts(s_area, g_flag, mode_kind):
    if g_flag == 0 or mode_kind == "jt_1p1_no_shear":
        return np.zeros(len(RAD_MODES), dtype=int)
    scale = 24.0 / max(s_area, 1.0)
    raw = [scale * (j_val * (j_val + 1) / k_val + 0.25 * k_val) for j_val, k_val in RAD_MODES]
    return np.clip(np.rint(raw).astype(int), 1, 14)


def qft_matrix(n_clock):
    dim = 1 << n_clock
    idx = np.arange(dim)
    return (np.exp(2j * np.pi / dim) ** np.outer(idx, idx)) / np.sqrt(dim)


def qft_clock_pass_probabilities(shifts, clock_cap_bins):
    n_clock, n_rad = 4, len(shifts)
    dim_c, dim_r = 1 << n_clock, 1 << n_rad
    u_qft = qft_matrix(n_clock)
    clock_init = np.zeros(dim_c, dtype=np.complex128)
    clock_init[1] = 1.0
    fourier_init = np.broadcast_to(u_qft @ clock_init, (dim_r, dim_c)).copy()
    bits = ((np.arange(dim_r)[:, None] >> np.arange(n_rad)[None, :]) & 1)
    tot_shift = np.minimum(bits @ shifts, dim_c - 2)
    phases = np.exp(+2j * np.pi * np.outer(tot_shift, np.arange(dim_c)) / dim_c)
    amps = (phases * fourier_init) @ u_qft.conj().T
    return np.sum(np.abs(amps[:, :clock_cap_bins]) ** 2, axis=1)


def simulate_diamond_ensemble(area_s_grid, g_flag, mode_kind, clock_cap=7):
    rows = [qft_clock_pass_probabilities(integer_focusing_shifts(s_val, g_flag, mode_kind), clock_cap)
            for s_val in area_s_grid]
    pass_matrix = np.vstack(rows)
    unnorm_weights = np.exp(-area_s_grid)[:, None] * pass_matrix
    z_total = float(np.sum(unnorm_weights))
    probs = unnorm_weights / z_total
    pos = probs[probs > 1e-15]
    s_vn = float(-np.sum(pos * np.log(pos)))
    mean_s = float(np.sum(np.sum(probs, axis=1) * area_s_grid))
    s_ref = float(area_s_grid[0])
    log_zd1 = float(np.log(z_total) + s_ref)
    # Exact identity S(rho_D) = <s_A> + ln(Z_D) = (<s_A> - s_ref) + ln(Z_{D,1})
    id_err = abs(s_vn - (mean_s + float(np.log(z_total))))
    return {"causal_diamond_hilbert_dim": int(np.count_nonzero(pass_matrix > 0.5)),
            "admitted_rad_modes_at_s_min": int(np.count_nonzero(pass_matrix[0] > 0.5)),
            "von_neumann_entropy_S": s_vn, "mean_bekenstein_hawking_s": mean_s,
            "log_Z_D": float(np.log(z_total)), "log_Z_D1_shifted": log_zd1,
            "lorentzian_trace_identity_error": id_err}


def circuit_gate_counts(n_area=3, n_clock=4, n_rad=7):
    qft_two_qubit = n_clock * (n_clock - 1)
    crz_focusing = n_area * n_clock * n_rad
    single_qubit = n_area + n_rad + 2 * n_clock
    return {"total_qubits": n_area + n_clock + n_rad, "single_qubit_gates": single_qubit,
            "controlled_phase_gates": qft_two_qubit + crz_focusing}


def run_quantum_diamond_circuit():
    area_grid = np.linspace(8.0, 15.0, 8)
    regimes = {
        "flat_QFT_no_gravity_GN0": simulate_diamond_ensemble(area_grid, 0, "3p1"),
        "JT_1p1_gravity_no_shear": simulate_diamond_ensemble(area_grid, 1, "jt_1p1_no_shear"),
        "GR_3p1_Raychaudhuri_shear": simulate_diamond_ensemble(area_grid, 1, "3p1"),
    }
    macro = []
    for s_base in (10.0, 40.0, 160.0, 640.0):
        res = simulate_diamond_ensemble(s_base + np.arange(8, dtype=float), 1, "3p1")
        macro.append({"s_horizon": s_base, "diamond_dim": res["causal_diamond_hilbert_dim"],
                      "S_fluct_rad_over_s_BH": res["log_Z_D1_shifted"] / s_base})
    return {"circuit_hardware_resources": circuit_gate_counts(),
            "regime_comparison": regimes, "macroscopic_area_scaling": macro}
