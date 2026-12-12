"""Small-ring spin reference with explicit receiver density matrices and local noise."""

from functools import lru_cache

import numpy as np

from ..active.parity.readout import rotations
from ..active.response import propagation
from ..active.spin_reference import _evolution
from ..local_information.verification import reduction
from ..resources.circuit import compile_mode
from ..resources.grouped.circuit import schedule
from ..resources.modes import local


@lru_cache(maxsize=32)
def _densities(size, angle, time, start, width):
    if not 1 <= width <= min(6, size // 2):
        raise ValueError("The spin reference supports blocks of at most six sites within a half-ring")
    chunks, _ = _evolution(size, angle, [0.0, time] if time else [0.0])
    states = next(chunks)[-1]
    sites = [(start + j) % size for j in range(width)]
    rho = np.stack([reduction(state, size, sites) for state in states.T])
    rho.setflags(write=False)
    return rho


def _apply(rho, first, matrix):
    # reduction places the first selected spin at the most significant bit.
    prefix = 1 << first
    suffix = rho.shape[-1] // (prefix * len(matrix))
    unitary = np.kron(np.kron(np.eye(prefix), matrix), np.eye(suffix))
    return unitary @ rho @ unitary.conj().T


def _noise(rho, site, channel, error):
    dimension = rho.shape[-1]
    mask = dimension >> (site + 1)
    basis = np.arange(dimension)
    bits = basis & mask
    projected = rho * (bits[:, None] == bits[None, :])
    if channel == "depolarize":
        # Replace both diagonal spin blocks by half their sum, preserving the rest's marginal.
        flip = basis ^ mask
        projected = (projected + projected[:, flip[:, None], flip[None, :]]) / 2
    return (1 - error) * rho + error * projected


def _two_site(rho, first, matrix, noise):
    rho = _apply(rho, first, matrix)
    rho = _noise(rho, first, *noise)
    return _noise(rho, first + 1, *noise)


def _rotate(rho, first, rotation, noise):
    matrix = np.eye(4, dtype=complex)
    # The mode compiler uses |10>, |01>. Matrix indices 1 and 2 are |01>, |10>.
    matrix[1:3, 1:3] = rotation[::-1, ::-1]
    return _two_site(rho, first, matrix, noise)


def _mode(rho, plan, noise):
    waves = propagation(plan["size"], plan["time"])
    receiver = local(waves, plan["start"], plan["width"])
    layers, output = compile_mode(receiver["mode"])
    for layer in layers:
        for first, rotation in layer:
            rho = _rotate(rho, first, rotation, noise)
    return rho, [output]


def _groups(rho, plan, noise):
    layers, outputs = schedule(plan["width"], plan["bits"])
    for layer in layers:
        for control, target in layer:
            permutation = [0, 1, 3, 2] if control < target else [0, 3, 2, 1]
            rho = _two_site(rho, min(control, target), np.eye(4)[permutation], noise)
    return rho, outputs


def _string(rho, plan, noise):
    width = plan["width"]
    if plan["family"] in ("pair", "grouped"):
        left, right = rotations()
        rho = _rotate(rho, 0, left, noise)
        rho = _rotate(rho, width - 2, right, noise)
    # Rows are the bras of the respective +1, -1 eigenstates of Y and X.
    rho = _apply(rho, 0, np.array([[1, -1j], [1, 1j]]) / np.sqrt(2))
    rho = _apply(rho, width - 1, np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    if plan["family"] == "grouped":
        return _groups(rho, plan, noise)
    return rho, range(width)


def _score(rho, outputs, plan):
    if len(outputs) != plan["bits"]:
        raise ValueError("Readout count disagrees with receiver")
    basis = np.arange(rho.shape[-1])
    sign = np.ones(len(basis))
    for site in outputs:
        bit = (basis >> (plan["width"] - 1 - site)) & 1
        sign *= (1 - 2 * bit) * (1 - 2 * plan["p"])
    if plan["family"] in ("site", "mode"):
        sign *= -1  # Occupied means bit one, whereas positive parity means bit zero.
    populations = np.diagonal(rho, axis1=1, axis2=2).real
    if not np.allclose(populations.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ArithmeticError("Receiver density lost normalization")
    direction = {"A": 1, "B": -1}[plan["on_one"]]
    return (1 + direction * np.array([1, -1]) * (populations @ sign)) / 2


def probabilities(plan, actual_time, channel, error):
    """Return conditional success probabilities P(A|A), P(B|B) under the fixed decision rule."""
    if channel not in ("dephase", "depolarize") or not 0 <= error <= 1 or not 0 <= plan["p"] <= 1:
        raise ValueError("Invalid receiver noise model")
    rho = _densities(plan["size"], plan["angle"], actual_time, plan["start"], plan["width"])
    noise = channel, error
    if plan["family"] == "site":
        outputs = [0]
    elif plan["family"] == "mode":
        rho, outputs = _mode(rho, plan, noise)
    elif plan["family"] in ("bare", "pair", "grouped"):
        rho, outputs = _string(rho, plan, noise)
    else:
        raise ValueError("Unknown receiver family")
    return _score(rho, outputs, plan)
