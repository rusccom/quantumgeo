import numpy as np

from xxz_tomography.geometry.validation import full_reference

from .physics import PHASES, energy_coefficient, evolve, ground


def maximum(values):
    return float(np.max(np.abs(values)))


def discrepancies(ring, runs, reference, coefficient):
    e0, entropy, chi = reference
    plus, minus = runs["plus"], runs["minus"]
    psi = ring["state"]
    return {
        "ground_energy": abs(float(e0) - ring["e0"]),
        "ground_residual": float(np.linalg.norm(ring["h"] @ psi - ring["e0"] * psi)),
        "spin_flip_ground": float(abs(1 - abs(psi @ psi[::-1]))),
        "norm_squared": max(maximum(r["norm"] - 1) for r in runs.values()),
        "energy_drift": max(maximum(r["energy"] - r["energy"][0]) for r in runs.values()),
        "initial_entropy": max(maximum(r["entropy"][0] - entropy[1:]) for r in runs.values()),
        "initial_remote_bond": max(maximum(r["bond"][0] - e0 / ring["size"]) for r in runs.values()),
        "opposite_spin": maximum(plus["spin"] + minus["spin"]),
        "equal_entropy": maximum(plus["entropy"] - minus["entropy"]),
        "equal_energy": maximum(plus["energy"] - minus["energy"]),
        "equal_bond": maximum(plus["bond"] - minus["bond"]),
        **identities(ring, runs, chi, coefficient),
    }


def identities(ring, runs, chi, coefficient):
    energy, signal = [], []
    for label, phase in PHASES.items():
        predicted = coefficient * (1 - np.cos(phase))
        energy.append(maximum(runs[label]["energy"] - ring["e0"] - predicted))
        signal.append(maximum(runs[label]["spin"] + np.sin(phase) * chi))
    return {"energy_formula": max(energy), "response_formula": max(signal)}


def observables(label, run, reference, size):
    e0, entropy, _ = reference
    spin = run["spin"][:, size // 2 - 2]
    bond = run["bond"] - e0 / size
    change = run["entropy"] - entropy[1:]
    return {
        "phi_over_pi": float(PHASES[label] / np.pi),
        "extra_energy": float(run["energy"][0] - e0),
        "max_abs_spin_all_sites": maximum(run["spin"]),
        "max_abs_remote_spin": maximum(spin),
        "max_abs_remote_bond_change": maximum(bond[:, 0]),
        "max_abs_antipodal_spin": maximum(run["spin"][:, size // 2]),
        "max_abs_antipodal_bond_change": maximum(bond[:, 1]),
        "max_abs_block_entropy_change": maximum(change),
        "remote_spin": spin.tolist(),
        "remote_bond_change": bond[:, 0].tolist(),
        "half_ring_entropy_change": change[:, -1].tolist(),
    }


def calculate(size, delta):
    time = np.linspace(0, size / 2, 4 * size + 1)
    ring = ground(size, delta)
    reference = full_reference(size, delta, time)
    coefficient = energy_coefficient(ring)
    runs = {label: evolve(ring, phase, time) for label, phase in PHASES.items()}
    errors = discrepancies(ring, runs, reference, coefficient)
    if coefficient <= 0 or not np.all(np.asarray(list(errors.values())) < 1e-9):
        raise ArithmeticError(f"XXZ control failed at L={size}, Δ={delta}: {errors}")
    return {
        "size": size,
        "delta": delta,
        "ground_energy": ring["e0"],
        "spectral_gap": ring["gap"],
        "energy_coefficient": coefficient,
        "time": time.tolist(),
        "ground_block_entropies": reference[1][1:].tolist(),
        "max_absolute_errors": errors,
        "phases": {key: observables(key, run, reference, size) for key, run in runs.items()},
    }
