"""Compress the two endpoint wave packets before reading a Pauli string."""

import json
from pathlib import Path

import numpy as np
from scipy.special import jv

from ..front import BLOCK_TIME, PLAN
from ..response import block, propagation

DESIGN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def rotations():
    weights = np.array([-1j * jv(1, BLOCK_TIME), -jv(2, BLOCK_TIME)])
    a, b = weights / np.linalg.norm(weights)
    left = np.array([[a.conjugate(), b.conjugate()], [-b, a]])
    right = left[::-1, ::-1].copy()
    for matrix in (left, right):
        if abs(np.linalg.det(matrix) - 1) > 1e-12 or np.max(abs(matrix @ matrix.conj().T - np.eye(2))) > 1e-12:
            raise ArithmeticError("Invalid pair rotation")
    return left, right


def mean_product(waves, size, left, right):
    """Mean for A. The different modes of B give the opposite sign."""
    m = size // 2
    u, v = waves
    ul, vl = left[0] @ u[1:3], left[0] @ v[1:3]
    ur, vr = right[1] @ u[m - 2:m], right[1] @ v[m - 2:m]
    delta = 2j * (ul * vr.conjugate() - vl * ur.conjugate())
    return float(delta.imag)


def results(size):
    if size < 12:
        raise ValueError("The pair rotations need distinct sites")
    half = size // 2
    waves = propagation(size, BLOCK_TIME)
    bare = mean_product(waves, size, np.eye(2), np.eye(2))
    mixed = mean_product(waves, size, *rotations())
    optimum = block(waves, np.pi, slice(1, half))
    if max(abs(bare), abs(mixed)) > optimum + 1e-10:
        raise ArithmeticError("Product measurement exceeds trace-distance bound")
    return dict(size=size, measured=half - 1, bare=(1 + bare) / 2, mixed=(1 + mixed) / 2,
                optimum=(1 + optimum) / 2, meets_target=(1 + mixed) / 2 >= PLAN["target"])


def sensitivity(row):
    count = row["measured"]
    signal = 2 * row["mixed"] - 1
    threshold = 2 * PLAN["target"] - 1
    maximum = float(-.5 * np.expm1(np.log(threshold / signal) / count)) if signal >= threshold else None
    for p in DESIGN["flip_probabilities"]:
        distance = signal * (1 - 2 * p)**count
        yield dict(size=row["size"], measured=count, error=p, max_error=maximum,
                   contrast=distance, success=(1 + distance) / 2)


def limit():
    one, two = jv(1, BLOCK_TIME)**2, jv(2, BLOCK_TIME)**2
    return dict(bare=float(.5 + one), mixed=float(.5 + one + two), optimum=1.)
