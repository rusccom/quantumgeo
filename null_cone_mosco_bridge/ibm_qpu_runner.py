"""Execute A/B causal-diamond experiment on real IBM Quantum QPU via Qiskit Runtime SamplerV2."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from null_cone_mosco_bridge.noncommuting_scrambling import build_scrambled_diamond_circuit

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def connect_ibm_service():
    load_dotenv(Path.home() / ".env")
    load_dotenv()
    token = os.environ.get("QISKIT_IBM_TOKEN") or os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("QISKIT_IBM_INSTANCE") or None
    if token:
        return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
    return QiskitRuntimeService(channel="ibm_quantum_platform", instance=instance)


def select_target_backend(service):
    preferred = os.environ.get("QISKIT_IBM_BACKEND")
    if preferred:
        return service.backend(preferred)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=8)


def analyze_diamond_counts(counts_dict):
    total_shots = sum(counts_dict.values())
    kept = {int(bits, 2): cnt for bits, cnt in counts_dict.items()
            if ((int(bits, 2) >> 2) & 0b111) < 4}
    kept_shots = sum(kept.values())
    surv_prob = kept_shots / max(total_shots, 1)
    if kept_shots == 0:
        return {"total_shots": total_shots, "diamond_survival_prob": 0.0, "empirical_entropy": 0.0}
    probs = np.array(list(kept.values()), dtype=float) / kept_shots
    s_emp = float(-np.sum(probs * np.log(probs)))
    return {"total_shots": int(total_shots), "postselected_shots": int(kept_shots),
            "diamond_survival_prob": float(surv_prob), "empirical_entropy": s_emp}


def run_live_ibm_experiment(shots=4096):
    service = connect_ibm_service()
    backend = select_target_backend(service)
    qc_flat = build_scrambled_diamond_circuit(0, 1.1, True)
    qc_grav = build_scrambled_diamond_circuit(1, 1.1, True)
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    isa_pubs = [pm.run(qc_flat), pm.run(qc_grav)]
    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_pubs, shots=shots)
    res = job.result()
    c_flat = next(iter(res[0].data.values())).get_counts()
    c_grav = next(iter(res[1].data.values())).get_counts()
    st_f, st_g = analyze_diamond_counts(c_flat), analyze_diamond_counts(c_grav)
    p_f, p_g = st_f["diamond_survival_prob"], st_g["diamond_survival_prob"]
    se = float(np.sqrt(max(p_f * (1.0 - p_f) + p_g * (1.0 - p_g), 1e-12) / shots))
    return {"job_id": job.job_id(), "backend_name": backend.name, "shots": shots,
            "flat_control_GN0": st_f, "gr_3p1_scrambled": st_g,
            "truncation_contrast": p_f - p_g, "experimental_z_score": (p_f - p_g) / se,
            "raw_counts": {"flat_control": c_flat, "gr_3p1_scrambled": c_grav}}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "ibm_qpu_experiment.json"
    report = run_live_ibm_experiment(4096)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"IBM QPU Job {report['job_id']} on {report['backend_name']} saved to {out_file}")


if __name__ == "__main__":
    main()
