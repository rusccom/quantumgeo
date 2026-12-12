"""Optimize the rotation angle and identify a single extremal eigenmode."""

import numpy as np
from scipy.optimize import brentq

from xxz_tomography.geometry.free_ring import momenta

from ..active.response import block, propagation
from .circuit import compile_mode


def optimal(waves):
    u, v = waves
    a, b = np.linalg.norm(u), np.linalg.norm(v)
    c = np.vdot(u, v)
    if abs(c.imag) > 1e-10:
        raise ArithmeticError("The closed-form angle requires a real overlap")
    if a * b == 0:
        return dict(angle=0., mode=np.eye(1, len(u), dtype=complex)[0], signed=0.)
    overlap = c.real if abs(c.real) > 1e-13 * a * b else 0.
    sign = 1 if overlap >= 0 else -1
    angle = 2 * np.arctan2(a * b, abs(overlap))
    mode = (u / a + 1j * sign * v / b) / np.sqrt(2)
    return dict(angle=float(angle), mode=mode, signed=float(-2 * sign * a * b))


def section(waves, start, width):
    size = len(waves[0])
    if not 0 <= start < size or not 1 <= width <= size // 2:
        raise ValueError("Invalid receiver interval")
    # A hop across the seam passes the other M−1 particles, with M=size/2 even.
    sites = start + np.arange(width)
    return tuple(np.where(sites < size, 1, -1) * w[sites % size] for w in waves)


def local(waves, start, width):
    u, v = section(waves, start, width)
    block_sites = (start + np.arange(width)) % len(waves[0])
    # Both source columns start on even sites. Remove forbidden roundoff before normalizing.
    u[block_sites == len(waves[0]) // 2] = 0
    v[block_sites == 0] = 0
    return optimal(tuple(np.where(block_sites % 2, 1j * w.imag, w.real) for w in (u, v)))


def validate(waves, start, width):
    result = local(waves, start, width)
    shifted = tuple(np.roll(w, -start) for w in waves)
    distance = block(shifted, result["angle"], slice(0, width))
    if abs(distance - abs(result["signed"])) > 1e-9:
        raise ArithmeticError("Disagreement with the independent trace-distance formula")
    layers, output = compile_mode(result["mode"])
    expected = (width + 1) // 2 if width > 1 else 0
    if sum(map(len, layers)) != width - 1 or len(layers) != expected:
        raise ArithmeticError("Incorrect circuit size")
    return result, (start + output) % len(waves[0])


def perfect(size):
    energies = np.cos(momenta(size))
    time = brentq(lambda t: float(np.mean(np.cos(t * energies))), 0., np.pi, xtol=1e-14)
    waves = propagation(size, time)
    width = size // 2 - 1
    setup, output = validate(waves, 1, width)
    if abs(waves[0][0]) > 1e-12 or abs(abs(setup["signed"]) - 1) > 1e-10:
        raise ArithmeticError("No complete separation at the return zero")
    return dict(size=size, time=float(time), angle=setup["angle"], width=width, output=output,
                gates=width - 1, depth=size // 4, return_residual=float(abs(waves[0][0])))
