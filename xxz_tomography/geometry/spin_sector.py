from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from .entropy import occupations


@dataclass
class SpinSector:
    size: int
    states: np.ndarray
    hamiltonian: object
    energy: float
    ground: np.ndarray
    residual: float


def transitions(states, index, bond, size):
    mask = (1 << bond) | (1 << ((bond + 1) % size))
    bits = states & mask
    rows = np.flatnonzero((bits != 0) & (bits != mask)).astype(np.int32)
    return rows, index[states[rows] ^ mask]


def sector_matrix(states, size, delta):
    index = np.empty(1 << size, dtype=np.int32)
    index[states] = np.arange(len(states), dtype=np.int32)
    bonds = [transitions(states, index, bond, size) for bond in range(size)]
    rows, cols = (np.concatenate(part) for part in zip(*bonds))
    matrix = coo_matrix((np.full(len(rows), 0.5), (rows, cols)),
                        shape=(len(states), len(states))).tocsr()
    rotated = ((states << 1) & ((1 << size) - 1)) | (states >> (size - 1))
    walls = np.bitwise_count(states ^ rotated)
    matrix.setdiag(delta * (size / 4 - 0.5 * walls))
    matrix.sort_indices()
    return matrix


def solve_sector(size, delta):
    states = np.flatnonzero(occupations(size) == size // 2).astype(np.uint32)
    matrix = sector_matrix(states, size, delta)
    initial = np.random.default_rng(20261203).standard_normal(len(states))
    energies, vectors = eigsh(matrix, k=1, which="SA", v0=initial, tol=2e-13)
    energy, ground = float(energies[0]), vectors[:, 0]
    residual = float(np.linalg.norm(matrix @ ground - energy * ground))
    if residual > 1e-9 or abs(ground @ ground - 1) > 1e-11:
        raise ArithmeticError("Ground-state residual or norm failed")
    return SpinSector(size, states, matrix, energy, ground, residual)
