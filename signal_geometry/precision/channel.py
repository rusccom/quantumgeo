"""Exact average of a real two-mode rotation with independent angle signs."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..irregular.program import rotations
from ..irregular.search import damp, rotate

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "protocol.json").read_text(encoding="utf-8"))


def settings(error, jitter):
    return 1-error, float(np.cos(jitter)), float(np.cos(2*jitter))


def snap(angles, bits):
    step = 2*np.pi / 2**bits
    return np.rint(angles / step) * step


@lru_cache(maxsize=8)
def grid(bits):
    angles = np.arange(2**bits) * (2*np.pi / 2**bits)
    return angles, np.array([np.cos(angles), np.sin(angles), np.cos(2*angles), np.sin(2*angles)])


def blur(matrix, j, noise):
    _, first, second = noise
    part = slice(j, j+2)
    block = matrix[part, part].copy()
    center = block.trace() / 2
    matrix[part] *= first
    matrix[:, part] *= first
    matrix[part, part] = second * block
    matrix[j, j] += (1-second) * center
    matrix[j+1, j+1] += (1-second) * center


def step(matrix, j, v, noise):
    damp(matrix, j, noise[0])
    rotate(matrix, j, v)
    blur(matrix, j, noise)


def dual(matrix, j, v, noise):
    blur(matrix, j, noise)
    rotate(matrix, j, v.T)
    damp(matrix, j, noise[0])


def projector(width):
    matrix = np.zeros((width, width))
    matrix[width//2, width//2] = 1.
    return matrix


def evolve(width, edges, angles, noise):
    matrix = projector(width)
    for j, v in zip(edges, rotations(angles), strict=True):
        step(matrix, j, v, noise)
    return matrix


def harmonics(rows, target, j, noise):
    q, first, second = noise
    active = rows[:, j:j+2]
    pair = target[:, j:j+2]
    cross = target @ rows.T - pair @ active.T
    x = (active[0, 0] - active[1, 1]) / 2
    y = q**2 * active[0, 1]
    u = (pair[0, 0] - pair[1, 1]) / 2
    v = pair[0, 1]
    return np.array([2*q*first * cross.trace(), 2*q*first * (cross[1, 0] - cross[0, 1]),
                     2*second * (x*u + y*v), 2*second * (x*v - y*u)])


def sweep(edges, angles, target, bits, noise):
    matrix = projector(len(target))
    history = []
    for j, v in zip(edges, rotations(angles), strict=True):
        history.append(matrix[j:j+2].copy())
        step(matrix, j, v, noise)
    adjoint = target.copy()
    axis, basis = grid(bits)
    changes = 0
    for k in reversed(range(len(edges))):
        j = edges[k]
        values = harmonics(history[k], adjoint[j:j+2], j, noise) @ basis
        best = int(np.argmax(values))
        old = round(angles[k] / axis[1]) % len(axis)
        if values[best] > values[old] + 1e-14:
            angles[k] = axis[best]
            changes += 1
        dual(adjoint, j, rotations(angles[k:k+1])[0], noise)
    return changes, float(adjoint[len(target)//2, len(target)//2])
