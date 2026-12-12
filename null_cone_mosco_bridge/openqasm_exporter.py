"""Export and round-trip verify OpenQASM 2.0 (IBM Composer) and OpenQASM 3.0 (Heron ISA) circuits."""
from pathlib import Path

import numpy as np
from qiskit import qasm2, qasm3, transpile
from qiskit.quantum_info import Statevector

from null_cone_mosco_bridge.noncommuting_scrambling import build_scrambled_diamond_circuit

QASM_DIR = Path(__file__).resolve().parent / "qasm"


def strip_final_measurements(qc):
    clean = qc.remove_final_measurements(inplace=False)
    return clean


def verify_prob_equivalence(qc_ref, qc_loaded):
    sv_ref = Statevector.from_instruction(strip_final_measurements(qc_ref)).probabilities()
    sv_chk = Statevector.from_instruction(strip_final_measurements(qc_loaded)).probabilities()
    return float(np.max(np.abs(sv_ref - sv_chk)))


def export_composer_qasm2(g_flag, filename):
    qc_orig = build_scrambled_diamond_circuit(g_flag, 1.1, True)
    qc_tr = transpile(qc_orig, basis_gates=["rx", "rz", "x", "cx"],
                      optimization_level=3, seed_transpiler=42)
    qasm_text = qasm2.dumps(qc_tr)
    out_path = QASM_DIR / filename
    out_path.write_text(qasm_text, encoding="utf-8")
    qc_round = qasm2.loads(qasm_text)
    ops = {str(k): int(v) for k, v in qc_tr.count_ops().items()}
    return {"file": f"qasm/{filename}", "format": "OpenQASM 2.0 (IBM Quantum Composer)",
            "depth": int(qc_tr.depth()), "gate_counts": ops,
            "roundtrip_max_prob_error": verify_prob_equivalence(qc_orig, qc_round)}


def export_heron_qasm3(g_flag, filename):
    qc_orig = build_scrambled_diamond_circuit(g_flag, 1.1, True)
    qc_tr = transpile(qc_orig, basis_gates=["cz", "sx", "rz", "x"],
                      optimization_level=3, seed_transpiler=42)
    qasm_text = qasm3.dumps(qc_tr)
    out_path = QASM_DIR / filename
    out_path.write_text(qasm_text, encoding="utf-8")
    qc_round = qasm3.loads(qasm_text)
    ops = {str(k): int(v) for k, v in qc_tr.count_ops().items()}
    return {"file": f"qasm/{filename}", "format": "OpenQASM 3.0 (IBM Heron ISA)",
            "depth": int(qc_tr.depth()), "gate_counts": ops,
            "roundtrip_max_prob_error": verify_prob_equivalence(qc_orig, qc_round)}


def run_openqasm_export():
    QASM_DIR.mkdir(parents=True, exist_ok=True)
    c_grav = export_composer_qasm2(1, "composer_3p1_scrambled.qasm")
    c_flat = export_composer_qasm2(0, "composer_flat_control.qasm")
    h_grav = export_heron_qasm3(1, "heron_isa_3p1_scrambled.qasm")
    max_err = max(c_grav["roundtrip_max_prob_error"],
                  c_flat["roundtrip_max_prob_error"],
                  h_grav["roundtrip_max_prob_error"])
    return {"composer_3p1_scrambled": c_grav,
            "composer_flat_control": c_flat,
            "heron_isa_3p1_scrambled": h_grav,
            "all_roundtrip_probability_errors_below_1e_10": max_err < 1e-10}
