"""Compress one normalized orbital into a single measured site by parallel nearest-neighbor rotations."""

import numpy as np

from ..active.parity.spin_parity import _rotate
from ..active.spin_reference import _evolution
from ..spin_control import _exchanges


def _merge(vector, index, keep_right):
    pair = vector[index : index + 2]
    scale = max(abs(pair))
    if scale == 0:
        return index, np.eye(2, dtype=complex)
    # Normalize real components before complex division, including for subnormal tails.
    a, b = pair.real / scale + 1j * (pair.imag / scale)
    norm = np.hypot(abs(a), abs(b))
    if keep_right:
        matrix = np.array([[b, -a], [a.conjugate(), b.conjugate()]]) / norm
    else:
        matrix = np.array([[a.conjugate(), b.conjugate()], [-b, a]]) / norm
    pair[:] = matrix @ pair
    return index, matrix


def compile_mode(mode):
    """Return layers of (left index, SU(2) matrix) and the zero-based output site."""
    vector = np.array(mode, dtype=complex, copy=True)
    if vector.ndim != 1 or not abs(np.linalg.norm(vector) - 1) < 1e-10:
        raise ValueError("Expected a normalized one-dimensional mode")
    width = len(vector)
    output = width // 2
    layers = []
    for depth in range((width - 1) // 2):
        layer = []
        if depth < output - 1:
            layer.append(_merge(vector, depth, True))
        layer.append(_merge(vector, width - 2 - depth, False))
        layers.append(layer)
    if width > 1:
        layers.append([_merge(vector, output - 1, True)])
    vector[output] = abs(vector[output]) - 1
    if not np.linalg.norm(vector) < 1e-10:
        raise ArithmeticError("Mode compression failed")
    return layers, output


def spin_mean(size, time, angle, start, mode):
    """Return the A and B probabilities of occupying the output spin in the full XX spin basis."""
    start %= size
    if len(mode) > size:
        raise ValueError("The block cannot visit a site twice")
    layers, output = compile_mode(mode)
    chunks, occupied = _evolution(size, angle, [0.0, time] if time else [0.0])
    states = next(chunks)[-1].copy()
    _, pairs = _exchanges(size)
    for layer in layers:
        for index, unitary in layer:
            _rotate(states, pairs[(start + index) % size], unitary)
    return (abs(states) ** 2).T @ occupied[:, (start + output) % size]
