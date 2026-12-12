"""Cross-check angle averaging, the coordinate maximizer and the physical sign."""

import itertools

import numpy as np

from ..active.response import coefficient, propagation
from ..dephasing import reference
from ..irregular.program import layers, rotations
from ..robustness.channel import occupation
from . import channel, physical
from .channel import PLAN


def complex_gates(edges, angles, phase):
    z = np.exp(1j*phase)
    factors = np.array([z[i:i+2] for i in edges])
    return rotations(angles) * factors[:, :, None] * factors.conj()[:, None, :]


def enumeration(error, delta):
    edges = [2, 1, 0, 2]
    angles = np.pi/8 * np.array([1., -2., 4., 3.])
    phase = np.pi/8 * np.array([3., 0., -1., 6.])
    z = np.exp(1j*phase)
    noise = channel.settings(error, delta)
    predicted = channel.evolve(4, edges, angles, noise) * np.outer(z, z.conj())
    waves = [u[1:5] for u in propagation(12, 1.96)]
    signal = occupation(waves, predicted, coefficient(np.pi/2))
    exact, spin = [], []
    for signs in itertools.product((-1, 1), repeat=len(edges)):
        gates = complex_gates(edges, angles + delta*np.array(signs), phase)
        program = layers(edges, gates)
        exact.append(reference.dense(4, 2, program, error))
        spin.append(reference.spin(4, 2, program, error))
    return float(np.max(abs(predicted-np.mean(exact, axis=0)))), float(abs(signal-np.mean(spin)))


def direct(score, labels, position, noise):
    edges, angles = labels
    choices, _ = channel.grid(4)
    values = []
    for angle in choices:
        angles[position] = angle
        effect = channel.evolve(len(score), edges, angles, noise)
        values.append(float(np.sum(effect * score)))
    angles[position] = choices[np.argmax(values)]


def coordinate(error, delta):
    edges = [3, 5, 2, 4, 3, 1, 0, 6]
    angles = np.pi/8 * np.array([1, 2, 3, 6, 4, 1, 0, -2])
    noise = channel.settings(error, delta)
    rng = np.random.default_rng(349)
    matrix = rng.standard_normal((8, 8))
    score = matrix + matrix.T
    slow = angles.copy()
    for k in reversed(range(len(edges))):
        direct(score, (edges, slow), k, noise)
    _, value = channel.sweep(edges, angles, score, 4, noise)
    return abs(value - float(np.sum(score * channel.evolve(8, edges, slow, noise))))


def spectral(size, width, error):
    _, matrix = physical.signal(size, width)
    best = physical.optimum(matrix, error)
    gates = complex_gates(best["edges"], best["angles"], best["phase"])
    program = layers(best["edges"], gates)
    effect = reference.dense(width, width//2, program, error)
    return float(abs(np.trace(matrix @ effect) - best["sign"] * best["bound"]))


def controls():
    cases = list(itertools.product(PLAN["noise"], PLAN["jitter"]))
    gaps = [enumeration(e, d) for e, d in cases]
    matrix, spin = np.max(gaps, axis=0)
    slope = max(coordinate(e, d) for e, d in cases)
    tree = max(spectral(*case) for case in itertools.product(PLAN["sizes"], range(3, 33), PLAN["noise"]))
    if max(matrix, spin, slope, tree) > 1e-10:
        raise ArithmeticError("Independent angle or spin check failed")
    return dict(cases=len(cases), signs_per_case=16, matrix=float(matrix), spin=float(spin),
                discrete_sweep=slope, spectral=tree)
