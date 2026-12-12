"""Contrast of occupations and distinguishability on contiguous spin intervals."""

import numpy as np

from xxz_tomography.geometry.free_ring import momenta


def propagation(size, time):
    if size < 8 or size % 4:
        raise ValueError("Expected L=4m with m≥2")
    k = momenta(size)
    twist = np.exp(1j * np.pi * np.arange(size) / size)
    u = twist * np.fft.ifft(np.exp(-1j * time * np.cos(k)))
    v = np.roll(u, size // 2)
    v[:size // 2] *= -1
    return u, v


def coefficient(angle):
    return -1j * (np.exp(-1j * angle) - 1)


def contrast(waves, angle):
    u, v = waves
    return 2 * (coefficient(angle) * u * v.conj()).real


def block(waves, angle, interval):
    """Trace distance for a contiguous interval containing no antipodal pair."""
    u, v = (signal[interval] for signal in waves)
    if interval.step not in (1, None) or not 1 <= len(u) <= len(waves[0]) // 2:
        raise ValueError("Expected a nonempty interval of at most L/2 consecutive sites")
    alpha = coefficient(angle)
    c = np.vdot(u, v)
    g = (alpha * c.conjugate()).real
    determinant = 0. if len(u) == 1 else np.vdot(u, u).real * np.vdot(v, v).real - abs(c)**2
    if determinant < -1e-12:
        raise ArithmeticError("Negative Gram determinant")
    distance = abs(g) + np.sqrt(g**2 + abs(alpha)**2 * max(0., determinant))
    if not 0 <= distance <= 1 + 1e-12:
        raise ArithmeticError("Trace distance outside the physical range")
    return float(min(1., distance))


def receivers(size, time):
    m = size // 4
    waves = propagation(size, time)
    site, pair = slice(m, m + 1), slice(m, m + 2)
    return dict(site_quarter=block(waves, np.pi / 2, site), site_half=block(waves, np.pi, site),
                pair_quarter=block(waves, np.pi / 2, pair), pair_half=block(waves, np.pi, pair),
                broad_half=block(waves, np.pi, slice(1, 2 * m)))
