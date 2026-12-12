import numpy as np

from .entropy import fermion_entropy


def momenta(size):
    if size < 4 or size % 2:
        raise ValueError("Half filling requires an even ring with at least four sites")
    # The Jordan-Wigner boundary sign is fixed by the parity of the particle count.
    shift = 0.5 if (size // 2) % 2 == 0 else 0.
    return 2 * np.pi * (np.arange(size) + shift) / size


def free_ring(size, times):
    energies = np.cos(momenta(size))
    filled = energies < 0
    if filled.sum() != size // 2:
        raise ArithmeticError("Unexpected filling in the selected parity sector")
    phases = np.exp(-1j * np.outer(times, energies))
    occupied = np.fft.ifft(phases * filled, axis=1)
    empty = np.fft.ifft(phases * ~filled, axis=1)
    response = 2 * np.imag(occupied.conj() * empty)
    kernel = np.fft.ifft(filled)
    entropies = [fermion_entropy(kernel, block) for block in range(1, size // 2 + 1)]
    return dict(time=times, point_chi=response[:, :size // 2 + 1],
                entropy=np.array([0.] + entropies), energy=energies[filled].sum())
