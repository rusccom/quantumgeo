import numpy as np
from scipy.linalg import eigh_tridiagonal

from .entropy import spin_entropies
from .settings import time_grid
from .spin_sector import solve_sector


def spin_sources(sector):
    sources = np.empty((sector.size // 2 + 1, len(sector.states)))
    for site, row in enumerate(sources):
        row[:] = ((sector.states >> site) & 1) - 0.5
        row *= sector.ground
    return sources


def lanczos(sector, sources, steps):
    q = sources[0] / np.linalg.norm(sources[0])
    previous, coupling = np.zeros_like(q), 0.
    diagonal, off_diagonal, overlaps = [], [], []
    for _ in range(steps):
        overlaps.append(sources @ q)
        work = sector.hamiltonian @ q - coupling * previous
        alpha = float(q @ work)
        work -= alpha * q
        coupling = float(np.linalg.norm(work))
        diagonal.append(alpha - sector.energy)
        off_diagonal.append(coupling)
        if coupling < 1e-13:
            break
        previous, q = q, work / coupling
    return np.array(diagonal), np.array(off_diagonal), np.array(overlaps)


def evaluate(chain, times, count):
    diagonal, coupling, overlaps = chain
    count = min(count, len(diagonal))
    energies, eigenvectors = eigh_tridiagonal(diagonal[:count], coupling[:count - 1])
    spectral_weights = eigenvectors[0, :, None] * (eigenvectors.T @ overlaps[:count])
    # 2 Im <0|Sz_r exp[-i(H-E0)t] Sz_0|0>, with ||Sz_0|0>|| = 1/2.
    return -np.sin(np.outer(times, energies)) @ spectral_weights


def interacting_ring(size, delta):
    sector = solve_sector(size, delta)
    entropies = spin_entropies(sector)
    sources = spin_sources(sector)
    times = time_grid(size, delta)
    steps = 6 * size + 8
    chain = lanczos(sector, sources, steps)
    response = evaluate(chain, times, steps)
    coarse = evaluate(chain, times, steps - 24)
    error = float(np.max(np.abs(response - coarse)))
    if error > 2e-8:
        raise ArithmeticError(f"Krylov time series unresolved: {error:g}")
    return dict(time=times, entropy=entropies, point_chi=response, energy=sector.energy,
                ground_residual=sector.residual, krylov_error=error, krylov_steps=len(chain[0]))
