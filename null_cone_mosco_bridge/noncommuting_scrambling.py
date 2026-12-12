"""Non-commuting horizon scrambling causal-diamond circuit and NISQ noise threshold."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import DensityMatrix, Operator, Pauli

AREA_Q = (0, 1)
CLOCK_Q = (2, 3, 4)
RAD_Q = (5, 6, 7)
TWO_Q_PAULIS = tuple(Pauli(a + b) for a in "IXYZ" for b in "IXYZ" if (a + b) != "II")


def apply_scrambling_unitary(qc, strength):
    pairs = ((RAD_Q[0], RAD_Q[1], 1.0), (RAD_Q[1], RAD_Q[2], 0.85), (RAD_Q[0], RAD_Q[2], 0.65))
    for q_a, q_b, scale in pairs:
        qc.rxx(strength * scale, q_a, q_b)
        qc.ryy(0.73 * strength * scale, q_a, q_b)
        qc.rzz(0.41 * strength * scale, q_a, q_b)
    for idx, q_m in enumerate(RAD_Q):
        qc.rx(0.52 * strength * (idx + 1), q_m)
        qc.rz(0.37 * strength * (idx + 1), q_m)


def apply_null_ray_focusing(qc, ray_weights, g_flag):
    if g_flag == 0:
        return
    dim_c = 1 << len(CLOCK_Q)
    for m_idx, q_m in enumerate(RAD_Q):
        base_shift = ray_weights[m_idx]
        for k_idx, q_c in enumerate(CLOCK_Q):
            angle = 2.0 * np.pi * base_shift * (1 << k_idx) / dim_c
            qc.cp(angle, q_m, q_c)
            qc.mcp(-0.22 * angle, [AREA_Q[1], q_m], q_c)


def prepare_initial_registers(qc):
    qc.ry(0.72, AREA_Q[0])
    qc.ry(0.46, AREA_Q[1])
    qc.x(CLOCK_Q[0])
    for idx, q_m in enumerate(RAD_Q):
        qc.ry(0.92 + 0.18 * idx, q_m)
    qc.append(QFTGate(len(CLOCK_Q)), list(CLOCK_Q))


def build_scrambled_diamond_circuit(g_flag, scramble_strength=1.1, with_measurements=False):
    qc = QuantumCircuit(8, 8) if with_measurements else QuantumCircuit(8)
    prepare_initial_registers(qc)
    apply_null_ray_focusing(qc, (1.15, 1.85, 2.65), g_flag)
    apply_scrambling_unitary(qc, scramble_strength)
    apply_null_ray_focusing(qc, (0.95, 1.55, 2.35), g_flag)
    qc.append(QFTGate(len(CLOCK_Q)).inverse(), list(CLOCK_Q))
    if with_measurements:
        qc.measure(range(8), range(8))
    return qc


def dephase_rad_modes(dm):
    raw = dm.data
    for q_idx in RAD_Q:
        z_mat = dm.evolve(Pauli("Z"), [q_idx]).data
        op_z = Operator(Pauli("Z"))
        raw = 0.5 * (raw + DensityMatrix(raw).evolve(op_z, [q_idx]).data)
        _ = z_mat
    return DensityMatrix(raw)


def diamond_survival_and_state(rho_full):
    keep_idx = [idx for idx in range(rho_full.shape[0]) if ((idx >> 2) & 0b111) < 4]
    proj_block = rho_full[np.ix_(keep_idx, keep_idx)]
    prob_survive = float(np.real(np.trace(proj_block)))
    norm_block = proj_block / max(prob_survive, 1e-15)
    eigvals = np.linalg.eigvalsh(norm_block)
    pos = eigvals[eigvals > 1e-14]
    return prob_survive, norm_block, float(-np.sum(pos * np.log(pos)))


def dephased_markov_density(scramble_strength):
    qc_u = QuantumCircuit(8)
    prepare_initial_registers(qc_u)
    apply_null_ray_focusing(qc_u, (1.15, 1.85, 2.65), 1)
    dm = dephase_rad_modes(DensityMatrix.from_instruction(qc_u))
    qc_s = QuantumCircuit(8)
    apply_scrambling_unitary(qc_s, scramble_strength)
    dm = dephase_rad_modes(dm.evolve(qc_s))
    qc_v = QuantumCircuit(8)
    apply_null_ray_focusing(qc_v, (0.95, 1.55, 2.35), 1)
    qc_v.append(QFTGate(len(CLOCK_Q)).inverse(), list(CLOCK_Q))
    return dm.evolve(qc_v).data


def coherent_vs_dephased_witness(scramble_strength=1.1):
    rho_coh = DensityMatrix.from_instruction(
        build_scrambled_diamond_circuit(1, scramble_strength, False)
    ).data
    rho_cl = dephased_markov_density(scramble_strength)
    p_coh, blk_coh, s_coh = diamond_survival_and_state(rho_coh)
    p_cl, blk_cl, s_cl = diamond_survival_and_state(rho_cl)
    tr_dist = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(blk_coh - blk_cl))))
    return {"coherent_diamond_survival": p_coh, "dephased_classical_survival": p_cl,
            "interference_survival_shift": abs(p_coh - p_cl),
            "postselected_trace_distance": tr_dist,
            "coherent_diamond_entropy": s_coh, "dephased_diamond_entropy": s_cl}


def scrambling_noncommutativity_metrics(scramble_strength=1.1):
    qc_sub = QuantumCircuit(3)
    pairs = ((0, 1, 1.0), (1, 2, 0.85), (0, 2, 0.65))
    for q_a, q_b, scale in pairs:
        qc_sub.rxx(scramble_strength * scale, q_a, q_b)
        qc_sub.ryy(0.73 * scramble_strength * scale, q_a, q_b)
        qc_sub.rzz(0.41 * scramble_strength * scale, q_a, q_b)
    for idx in range(3):
        qc_sub.rx(0.52 * scramble_strength * (idx + 1), idx)
        qc_sub.rz(0.37 * scramble_strength * (idx + 1), idx)
    u_mat = Operator(qc_sub).data
    n_op = np.diag([float((b & 1) + 1.6 * ((b >> 1) & 1) + 2.4 * ((b >> 2) & 1)) for b in range(8)])
    comm_ratio = float(np.linalg.norm(u_mat @ n_op - n_op @ u_mat) / np.linalg.norm(n_op))
    v_op = Operator(Pauli("IIZ")).data
    w_t = u_mat.conj().T @ Operator(Pauli("ZII")).data @ u_mat
    otoc_val = float(np.real(np.trace(w_t.conj().T @ v_op.conj().T @ w_t @ v_op)) / 8.0)
    return {"commutator_norm_ratio": comm_ratio, "otoc_z0_z2_correlator": otoc_val}


def simulate_noisy_heron_survival(qc_raw, p_two_qubit):
    qc_isa = transpile(qc_raw, basis_gates=["cz", "sx", "rz", "x"],
                       optimization_level=2, seed_transpiler=42)
    dm = DensityMatrix.from_int(0, dims=256)
    for inst in qc_isa.data:
        qargs = [qc_isa.find_bit(q).index for q in inst.qubits]
        dm = dm.evolve(inst.operation, qargs)
        if len(qargs) == 2 and p_two_qubit > 0.0:
            err_sum = sum(dm.evolve(p_op, qargs).data for p_op in TWO_Q_PAULIS)
            dm = DensityMatrix((1.0 - p_two_qubit) * dm.data + (p_two_qubit / 15.0) * err_sum)
    surv, _, s_vn = diamond_survival_and_state(dm.data)
    return surv, s_vn, qc_isa.count_ops().get("cz", 0)


def nisq_noise_resilience_scan(shots=4096):
    qc_flat = build_scrambled_diamond_circuit(0, 1.1, False)
    qc_grav = build_scrambled_diamond_circuit(1, 1.1, False)
    rows = []
    for p_cz in (0.0, 0.001, 0.002, 0.005, 0.01, 0.02):
        p_f, _, _ = simulate_noisy_heron_survival(qc_flat, p_cz)
        p_g, s_g, n_cz = simulate_noisy_heron_survival(qc_grav, p_cz)
        se = np.sqrt(p_f * (1.0 - p_f) / shots + p_g * (1.0 - p_g) / shots)
        rows.append({"two_qubit_depol_p": p_cz, "heron_cz_gates": int(n_cz),
                     "flat_control_survival": p_f, "gr_3p1_scrambled_survival": p_g,
                     "truncation_contrast": p_f - p_g, "z_score_at_4096_shots": float((p_f - p_g) / se),
                     "gr_3p1_diamond_entropy": s_g})
    return rows


def run_noncommuting_scrambling():
    metrics = scrambling_noncommutativity_metrics(1.1)
    witness = coherent_vs_dephased_witness(1.1)
    noise_rows = nisq_noise_resilience_scan(4096)
    return {"scrambling_noncommutativity": metrics,
            "quantum_interference_witness": witness,
            "nisq_heron_noise_scan": noise_rows,
            "scope": "Simulated two-qubit depolarization. Scores are projected contrasts between circuits.",
            "projected_z_above_5_at_p_0_002": noise_rows[2]["z_score_at_4096_shots"] > 5.0}
