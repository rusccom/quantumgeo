"""Site occupations and reduced-state distances after a local z rotation on an XX ring."""

import numpy as np
from scipy.sparse.linalg import expm_multiply

from signal_geometry.local_information.verification import reduction, slater
from signal_geometry.spin_control import _exchanges, _hamiltonian


def _chunks(generator, initial, time):
    # Each window starts from the original pair at t=0 and uses absolute observation times.
    block = max(1, (32 * 1024**2) // initial.nbytes)
    if len(time) == 1:
        yield initial[None, :, :]
    for start in range(0, len(time) - 1, block):
        end = min(start + block, len(time) - 1)
        path = expm_multiply(
            generator, initial, start=time[start], stop=time[end], num=end - start + 1, traceA=0
        )
        yield path[1:] if start else path


def _evolution(size, angle, time):
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or not time.size or not np.isfinite(time).all():
        raise ValueError("Expected a finite vector of observation times")
    if time[0] != 0 or np.any(np.diff(time) <= 0):
        raise ValueError("The grid must increase from zero")
    if not np.allclose(time, np.linspace(0, time[-1], len(time)), rtol=0, atol=1e-12):
        raise ValueError("The grid must be uniformly spaced")
    spins, pairs = _exchanges(size)
    generator = -1j * _hamiltonian(np.ones(size), pairs)
    initial = np.column_stack((slater(size, 0), slater(size, 1)))
    initial *= np.exp(-1j * angle * spins[:, 0, None])
    return _chunks(generator, initial, time), spins + 0.5


def reference(size, angle, time):
    """Return occupations indexed by state (A, B), time, and site, with site zero the low bit."""
    chunks, occupied = _evolution(size, angle, time)
    values = [np.einsum("tba,bj->atj", abs(path) ** 2, occupied) for path in chunks]
    return np.concatenate(values, axis=1)


def block_distance(size, angle, time, sites):
    """Trace distance between the two reduced spin states at each observation time."""
    chunks, _ = _evolution(size, angle, time)
    sites = tuple(sites)
    distances = []
    for path in chunks:
        for pair in path:
            difference = reduction(pair[:, 0], size, sites) - reduction(pair[:, 1], size, sites)
            distances.append(0.5 * np.sum(abs(np.linalg.eigvalsh(difference))))
    return np.asarray(distances)
