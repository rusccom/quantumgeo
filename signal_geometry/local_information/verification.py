"""Check the exact construction in the momentum and full spin bases."""

from itertools import combinations

import numpy as np

from xxz_tomography.geometry.free_ring import momenta

from ..spin_control import _exchanges, _hamiltonian


def orbitals(size, parity):
    k = momenta(size)[parity::2]
    return np.exp(1j * np.outer(np.arange(size), k)) / np.sqrt(size)


def slater(size, parity):
    positions = np.array(list(combinations(range(size), size // 2)))
    indices = np.sum(1 << positions, axis=1)
    state = np.zeros(1 << size, dtype=complex)
    state[indices] = np.linalg.det(orbitals(size, parity)[positions])
    return state


def reduction(vector, size, subset):
    width = len(subset)
    order = [*subset, *(i for i in range(size) if i not in subset)]
    axes = size - 1 - np.asarray(order)
    amplitudes = vector.reshape((2,) * size).transpose(axes).reshape(1 << width, -1)
    return amplitudes @ amplitudes.conj().T


def spin(size):
    half = size // 2
    a, b = slater(size, 0), slater(size, 1)
    identity = np.eye(1 << half) / (1 << half)
    h = _hamiltonian(np.ones(size), _exchanges(size)[1])
    residual = max(np.linalg.norm(h @ a), np.linalg.norm(h @ b))
    mixed, distances = [], []
    for offset in range(size):
        order = np.roll(np.arange(size), -offset)
        for state in (a, b):
            mixed.append(np.max(abs(reduction(state, size, order[:half]) - identity)))
        delta = reduction(a, size, order[:half + 1]) - reduction(b, size, order[:half + 1])
        distances.append(np.sum(abs(np.linalg.eigvalsh(delta))) / 2)
    validate([residual, max(mixed), *[abs(x - 1) for x in distances]])
    return dict(size=size, offsets=size, h_residual=float(residual), max_mixed_error=float(max(mixed)),
                min_trace_distance_next_block=float(min(distances)))


def subsets(size):
    a, b = slater(size, 0), slater(size, 1)
    errors = []
    for subset in combinations(range(size), size // 2):
        delta = reduction(a, size, subset) - reduction(b, size, subset)
        errors.append(float(np.max(abs(delta))))
    validate(errors)
    return dict(size=size, subsets=len(errors), max_element_difference=max(errors))


def validate(errors):
    if not all(np.isfinite(v) and v < 1e-10 for v in errors):
        raise ArithmeticError("Failure of the interval indistinguishability check")


def mode_data(size, parity):
    k = momenta(size)
    energies = np.cos(k)
    excess = energies * ((np.arange(size) % 2 == parity).astype(int) - (energies < 0))
    right = -np.sin(k) > 0
    phi = orbitals(size, parity)
    witness = -2 * np.vdot(phi[0], phi[size // 2]).imag
    return dict(right=float(excess[right].sum()), left=float(excess[~right].sum()),
                witness=float(witness), energy=float(energies[parity::2].sum()),
                current=float(-np.sin(2 * k[parity::2]).sum() / (2 * size)))


def compare(size):
    if size < 8 or size % 4:
        raise ValueError("The construction requires L=4m ≥ 8")
    a, b = mode_data(size, 0), mode_data(size, 1)
    gap = float(1 / np.cos(np.pi / size))
    validate([abs(a["right"] - b["right"] + gap), abs(a["left"] - b["left"] - gap),
              abs(a["witness"] + 1), abs(b["witness"] - 1), abs(a["energy"]), abs(b["energy"]),
              abs(a["current"]), abs(b["current"])])
    return dict(size=size, min_interval=size // 2 + 1, A=a, B=b, error_bound=gap / 2)
