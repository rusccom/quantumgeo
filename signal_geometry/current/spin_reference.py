"""Full XX spin-space evolution and energy current from adjacent bond commutators."""

import numpy as np
from scipy.sparse.linalg import eigsh, expm_multiply

from signal_geometry.spin_control import _exchanges, _hamiltonian, _site_energies


def _currents(states, couplings, pairs):
    bonds = [_hamiltonian(row, pairs) for row in np.diag(couplings)]
    for bond in bonds:
        bond.eliminate_zeros()
    current = np.empty((len(states), len(bonds)))
    for site, right in enumerate(bonds):
        left = bonds[site - 1]
        operator = 1j * (left @ right - right @ left)
        current[:, site] = np.einsum("ti,it->t", states.conj(), operator @ states.T).real
    return current


def reference(couplings, time):
    """Return site currents and excess energies on a uniformly spaced time grid."""
    couplings, time = np.asarray(couplings, dtype=float), np.asarray(time, dtype=float)
    if len(time) < 2 or not np.allclose(
        time, np.linspace(time[0], time[-1], len(time)), rtol=0, atol=1e-12
    ):
        raise ValueError("Expected at least two uniformly spaced times")
    spins, pairs = _exchanges(len(couplings))
    matrix = _hamiltonian(couplings, pairs)
    seed = np.random.default_rng(59).standard_normal(len(spins))
    _, vectors = eigsh(matrix, k=1, which="SA", v0=seed, tol=1e-13)
    ground = vectors[:, 0]
    initial = -2j * spins[:, 0] * ground
    states = expm_multiply(-1j * matrix, initial, start=time[0], stop=time[-1], num=len(time), traceA=0)
    equilibrium = _site_energies(ground[None, :], couplings, pairs)
    energy = _site_energies(states, couplings, pairs) - equilibrium
    return dict(current=_currents(states, couplings, pairs), energy=energy)
