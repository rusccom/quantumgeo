import numpy as np
from scipy.sparse.linalg import eigsh, expm_multiply

from xxz_tomography.geometry.entropy import entropy_terms
from xxz_tomography.xxz import reduced_rho, xxz_sparse

PHASES = {"zero": 0.0, "plus": np.pi / 2, "minus": -np.pi / 2, "pi": np.pi}


def ground(size, delta):
    matrix = xxz_sparse(size, delta)
    seed = np.random.default_rng(749).standard_normal(matrix.shape[0])
    levels, vectors = eigsh(matrix, k=2, which="SA", v0=seed, tol=1e-13)
    state = vectors[:, 0]
    spins = ((np.arange(1 << size)[:, None] >> np.arange(size)) & 1) - 0.5
    gap = float(levels[1] - levels[0])
    if not gap > 1e-8:
        raise ArithmeticError("Ground state not spectrally isolated")
    return dict(size=size, delta=delta, h=matrix, state=state, spins=spins, e0=float(levels[0]), gap=gap)


def xy_bond(states, spins, left, right):
    opposite = np.flatnonzero(spins[:, left] != spins[:, right])
    flipped = opposite ^ ((1 << left) | (1 << right))
    return 0.5 * np.sum(states[:, opposite].conj() * states[:, flipped], axis=1).real


def bond_energy(states, ring, left):
    spins = ring["spins"]
    right = (left + 1) % ring["size"]
    transverse = xy_bond(states, spins, left, right)
    longitudinal = (abs(states) ** 2) @ (spins[:, left] * spins[:, right])
    return transverse + ring["delta"] * longitudinal


def energy_coefficient(ring):
    states = ring["state"][None, :]
    neighbors = (1, ring["size"] - 1)
    return -float(sum(xy_bond(states, ring["spins"], 0, r)[0] for r in neighbors))


def block_entropy(state, size, length):
    spectrum = np.linalg.eigvalsh(reduced_rho(state, size, length))
    if spectrum.min() < -1e-11 or abs(spectrum.sum() - 1) > 1e-10:
        raise ArithmeticError("Invalid reduced state")
    return entropy_terms(spectrum)


def evolve(ring, phase, time):
    initial = np.exp(1j * phase * ring["spins"][:, 0]) * ring["state"]
    generator = -1j * ring["h"]
    states = expm_multiply(generator, initial, start=0.0, stop=time[-1], num=len(time), traceA=0.0)
    probabilities = abs(states) ** 2
    energy = np.sum(states.conj() * (ring["h"] @ states.T).T, axis=1).real
    size = ring["size"]
    entropies = [[block_entropy(psi, size, ell) for ell in range(1, size // 2 + 1)] for psi in states]
    return dict(
        norm=probabilities.sum(axis=1),
        spin=probabilities @ ring["spins"],
        energy=energy,
        bond=np.column_stack([bond_energy(states, ring, i) for i in (size // 2 - 2, size // 2 - 1)]),
        entropy=np.array(entropies),
    )
