"""Small reference using all 2**L spin configurations and explicit exchange matrix elements."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, expm_multiply


def _exchanges(size):
    states = np.arange(1 << size)
    spins = ((states[:, None] >> np.arange(size)) & 1) - 0.5
    pairs = []
    for j in range(size):
        k = (j + 1) % size
        left = states[spins[:, j] > spins[:, k]]
        pairs.append((left, left ^ ((1 << j) | (1 << k))))
    return spins, pairs


def _hamiltonian(couplings, pairs):
    row, col = (np.concatenate(indices) for indices in zip(*pairs))
    data = np.repeat(couplings / 2, len(pairs[0][0]))
    dim = 1 << len(couplings)
    directed = coo_matrix((data, (row, col)), shape=(dim, dim)).tocsr()
    return directed + directed.T


def _site_energies(states, couplings, pairs):
    bonds = np.empty((len(states), len(couplings)))
    for j, (a, b) in enumerate(pairs):
        coherence = np.sum(states[:, a].conj() * states[:, b], axis=1)
        bonds[:, j] = couplings[j] * coherence.real
    return (bonds + np.roll(bonds, 1, axis=1)) / 2


def full_spin(couplings, time):
    """Spin-space reference on a uniform time grid starting at zero."""
    spins, pairs = _exchanges(len(couplings))
    matrix = _hamiltonian(couplings, pairs)
    seed = np.random.default_rng(59).standard_normal(len(spins))
    values, vectors = eigsh(matrix, k=1, which="SA", v0=seed, tol=1e-13)
    ground = vectors[:, 0]
    point = spins * ground[:, None]
    bond = (point + np.roll(point, -1, axis=1)) / 2
    matrix.setdiag(np.full(len(ground), -values[0]))
    sources = np.column_stack((point[:, 0], bond[:, 0]))
    path = expm_multiply(-1j * matrix, sources, start=0, stop=time[-1], num=len(time))
    # exp(-i*pi*Sz_0)|ground> = -2i Sz_0|ground>. The overall phase drops out.
    equilibrium = _site_energies(ground[None, :], couplings, pairs)
    kicked = _site_energies(2 * path[:, :, 0], couplings, pairs)
    return dict(ground_energy=float(values[0]), energy=kicked - equilibrium,
                point=2 * (path[:, :, 0] @ point).imag, bond=2 * (path[:, :, 1] @ bond).imag)
