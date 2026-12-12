"""1D two-band Dirac chain on an L-ring (antiperiodic grid avoids gapless k).
Kernel built by direct Brillouin-zone summation over signed displacements."""
import numpy as np


def bloch_projector_1d(L, m):
    k = 2 * np.pi * (np.arange(L) + 0.5) / L
    d = np.stack([np.sin(k), np.zeros(L), m + np.cos(k)])
    norm = np.sqrt((d ** 2).sum(0))
    if not np.all(np.isfinite(norm)) or np.any(norm == 0):
        raise ValueError("Bloch vector is non-finite or gapless on the k-grid")
    dx, dy, dz = d / norm
    P = np.empty((2, 2, L), dtype=np.complex128)
    P[0, 0] = (1 - dz) / 2
    P[1, 1] = (1 + dz) / 2
    P[0, 1] = -(dx - 1j * dy) / 2
    P[1, 0] = -(dx + 1j * dy) / 2
    return P, k


def corr_kernel_1d(L, m, dmax):
    """C_ab(delta) for signed delta in [-dmax, dmax]: (1/L) sum_k P_ab(k) e^{ik delta}."""
    P, k = bloch_projector_1d(L, m)
    deltas = np.arange(-dmax, dmax + 1)
    phase = np.exp(1j * np.outer(deltas, k))
    return np.einsum("abk,dk->abd", P, phase) / L


def region_corr_1d(kern, ell):
    """Correlation matrix of an ell-site block; kernel indexed by signed offset."""
    off = (kern.shape[2] - 1) // 2
    x = np.arange(ell)
    dx = x[:, None] - x[None, :] + off
    C = np.empty((2 * ell, 2 * ell), dtype=np.complex128)
    for a in range(2):
        for b in range(2):
            C[a * ell:(a + 1) * ell, b * ell:(b + 1) * ell] = kern[a, b][dx]
    return (C + C.conj().T) / 2
