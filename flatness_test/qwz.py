"""Qi-Wu-Zhang two-band model on an LxL torus: exact ground-state correlations."""
import numpy as np


def bloch_projector(L, m):
    """Lower-band projector P(k) = (1 - d_hat.sigma)/2 on the k-grid, shape (2,2,L,L)."""
    k = 2 * np.pi * np.arange(L) / L
    kx, ky = np.meshgrid(k, k, indexing="ij")
    d = np.stack([np.sin(kx), np.sin(ky), m + np.cos(kx) + np.cos(ky)])
    norm = np.sqrt((d ** 2).sum(0))
    if not np.all(np.isfinite(norm)) or np.any(norm == 0):
        raise ValueError("Bloch vector is non-finite or gapless on the k-grid")
    dx, dy, dz = d / norm
    P = np.empty((2, 2, L, L), dtype=np.complex128)
    P[0, 0] = (1 - dz) / 2
    P[1, 1] = (1 + dz) / 2
    P[0, 1] = -(dx - 1j * dy) / 2
    P[1, 0] = -(dx + 1j * dy) / 2
    return P


def corr_kernel(L, m):
    """C_ab(delta r) for all displacements, via inverse FFT of the projector."""
    return np.fft.ifft2(bloch_projector(L, m), axes=(2, 3))


def region_corr(kern, ell):
    """Correlation matrix of an ell x ell block; dimension 2*ell^2."""
    L = kern.shape[2]
    xs, ys = np.meshgrid(np.arange(ell), np.arange(ell), indexing="ij")
    x, y = xs.ravel(), ys.ravel()
    dx = (x[:, None] - x[None, :]) % L
    dy = (y[:, None] - y[None, :]) % L
    n = ell * ell
    C = np.empty((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2):
        for b in range(2):
            C[a * n:(a + 1) * n, b * n:(b + 1) * n] = kern[a, b][dx, dy]
    return (C + C.conj().T) / 2
