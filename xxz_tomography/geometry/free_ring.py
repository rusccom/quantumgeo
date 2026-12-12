import numpy as np

from .entropy import fermion_entropy
from .settings import time_grid


def free_ring(size):
    # Even fermion parity gives antiperiodic fermions on the periodic spin ring.
    momenta = 2 * np.pi * (np.arange(size) + 0.5) / size
    energies = np.cos(momenta)
    filled = energies < 0
    if size % 4 or filled.sum() != size // 2:
        raise ValueError("This calculation uses rings divisible by four at half filling")
    times = time_grid(size, 0.0)
    phases = np.exp(-1j * np.outer(times, energies))
    occupied = np.fft.ifft(phases * filled, axis=1)
    empty = np.fft.ifft(phases * ~filled, axis=1)
    response = 2 * np.imag(occupied.conj() * empty)
    kernel = np.fft.ifft(filled)
    entropies = [fermion_entropy(kernel, block) for block in range(1, size // 2 + 1)]
    return dict(time=times, point_chi=response[:, :size // 2 + 1],
                entropy=np.array([0.] + entropies), energy=energies[filled].sum())
