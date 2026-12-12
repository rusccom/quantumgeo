"""Audit the local source identities, including both sides of each gate."""

import math

import numpy as np

from ..dephasing.entropy import potential
from .search import damp, rotate


def observables(block, probe):
    return block.conj().T @ probe, np.sum(abs(block)**2, axis=0)


def future(edges, matrices, q, probe):
    product = np.eye(len(probe), dtype=complex)
    events = []
    for j, v in reversed(list(zip(edges, matrices, strict=True))):
        cols = product[:, j:j+2]
        after = observables(cols, probe)
        cols[:] = cols @ (q * v)
        events.append((observables(cols, probe), after))
    return product, reversed(events)


def event(matrix, j, pair):
    a, t = pair
    p = matrix.diagonal()[j:j+2].real
    w = matrix[j, j+1]
    h = abs(w)**2 / p.sum() if p.sum() > 0 else 0.
    coupling = 2 * (a[0].conj() * w * a[1]).real
    return np.array([p @ abs(a)**2, p @ t, h, h * np.sum(abs(a)**2), coupling])


def evolve(edges, matrices, q, probe):
    product, pairs = future(edges, matrices, q, probe)
    matrix = np.zeros_like(product)
    center = len(probe) // 2
    matrix[center, center] = 1
    before, after = np.zeros((2, 5))
    for j, v, pair in zip(edges, matrices, pairs, strict=True):
        before += event(matrix, j, pair[0])
        damp(matrix, j, q)
        rotate(matrix, j, v)
        after += event(matrix, j, pair[1])
    return matrix, product[:, center], before, after


def diagnostics(result, probe, error):
    matrix, column, before, after = result
    rate = (1 - error)**(-2) - 1
    gain = np.vdot(probe, matrix @ probe).real
    diag = matrix.diagonal().real @ abs(probe)**2
    deviations = (gain - abs(np.vdot(column, probe))**2 - rate * before[0],
                  1 - np.vdot(column, column).real - rate * before[1],
                  gain - diag - after[4] + before[4])
    entropy = potential(matrix, np.arange(len(probe)))[0]
    energy, trace, cost, weighted, _ = before + after
    radius = math.ceil(math.log1p(cost) / math.log1p(rate))
    cap = 2 * (2 * radius + 1) * (1 + 2 / rate) + 8 * cost * (1 + rate)**(-radius) / rate
    excess = max(energy - 1 - 2*gain/rate, trace - 1 - 2/rate, cost - 3*entropy/error - .25,
                 weighted - cap, gain - 1 - 2*math.sqrt(weighted * energy))
    if max(excess, *map(abs, deviations)) > 1e-8:
        raise ArithmeticError("Event identities or bounds violated")
    return dict(balance_error=float(max(map(abs, deviations))), gain=float(gain), entropy=entropy,
                cost=float(cost), weighted=float(weighted), radius=radius, cap=float(cap))
