"""Independent dense and spin-space checks for circuits supplied in reverse layer order."""

import numpy as np

from ..robustness.spin import _densities, _rotate


def dense(width, output, layers, error):
    """Pull the measured occupation back through full one-particle matrices."""
    effect = np.zeros((width, width), dtype=complex)
    effect[output, output] = 1
    for left, matrices in layers:
        unitary = np.eye(width, dtype=complex)
        damping = np.eye(width)
        for site, rotation in zip(left, matrices, strict=True):
            block = slice(site, site + 2)
            unitary[block, block] = rotation
            damping[block, block] *= 1 - error
        damped = damping @ effect @ damping
        np.fill_diagonal(damped, np.diag(effect))
        effect = unitary.conj().T @ damped @ unitary
    return effect


def spin(width, output, layers, error):
    """Evolve both reduced spin states forward and return occupied(A) minus occupied(B)."""
    states = _densities(12, np.pi / 2, 1.96, 1, width)
    for left, matrices in reversed(layers):
        for site, rotation in zip(left, matrices, strict=True):
            states = _rotate(states, int(site), rotation, ("dephase", error))
    # The first block site occupies the high bit of the reduced spin basis.
    occupied = (np.arange(1 << width) & (1 << (width - 1 - output))) != 0
    probabilities = np.diagonal(states, axis1=1, axis2=2).real[:, occupied].sum(axis=1)
    return float(probabilities[0] - probabilities[1])
