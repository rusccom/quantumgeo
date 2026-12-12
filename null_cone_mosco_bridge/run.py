"""Execute full Mosco-Tomita-Slepian proofs, non-commuting scrambling, and OpenQASM export."""
import json
from pathlib import Path

from null_cone_mosco_bridge.chiral_fermion_limit import run_chiral_fermion_limit
from null_cone_mosco_bridge.mosco_expected_proof import run_mosco_expected_proof
from null_cone_mosco_bridge.noncommuting_scrambling import run_noncommuting_scrambling
from null_cone_mosco_bridge.openqasm_exporter import run_openqasm_export
from null_cone_mosco_bridge.quantum_diamond_circuit import run_quantum_diamond_circuit
from null_cone_mosco_bridge.raychaudhuri_bridge import run_raychaudhuri_bridge
from null_cone_mosco_bridge.slepian_analytic_proof import run_slepian_analytic_proof

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_bridge_report():
    return {
        "node_1a_mosco_tomita_iris_theorem": run_mosco_expected_proof(),
        "node_1b_chiral_xx_continuum_limit": run_chiral_fermion_limit(),
        "node_1c_slepian_analytic_proof": run_slepian_analytic_proof(),
        "node_2a_raychaudhuri_3p1_selection": run_raychaudhuri_bridge(),
        "node_2b_14qubit_null_cone_circuit": run_quantum_diamond_circuit(),
        "node_2c_noncommuting_scrambling_and_nisq": run_noncommuting_scrambling(),
        "node_2d_openqasm_hardware_exports": run_openqasm_export(),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "summary.json"
    report = build_bridge_report()
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved bridge proof & quantum circuit results to {out_file}")


if __name__ == "__main__":
    main()
