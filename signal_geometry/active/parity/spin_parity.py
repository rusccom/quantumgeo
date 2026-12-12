"""Direct spin-space readout of Y₁ Z₂ ... Z_{M−2} X_{M−1} after local pair rotations."""

import numpy as np

from ...spin_control import _exchanges
from ..front import BLOCK_TIME
from ..spin_reference import _evolution


def _rotate(states, pair, unitary):
    # _exchanges orders the two rows as |10>, |01> in increasing site order.
    indices = np.stack(pair)
    states[indices] = np.einsum("ab,bns->ans", unitary, states[indices])


def _readout(states, half):
    source = np.arange(len(states))
    target = source ^ (1 << 1) ^ (1 << (half - 1))
    # Y|b> = i (-1)^b |1-b>. The sign includes site 1 and every interior Z.
    mask = (1 << (half - 1)) - 2
    phase = np.where(np.bitwise_count(source & mask) % 2, -1j, 1j)
    values = np.sum(states[target].conj() * phase[:, None] * states, axis=0)
    if not np.all(np.abs(values.imag) < 1e-12):
        raise ArithmeticError("Nonreal expectation of a Hermitian spin product")
    return float(values[0].real), float(values[1].real)


def reference(size, left, right):
    """Return bare and rotated product expectations in the two evolved spin states."""
    half = size // 2
    chunks, _ = _evolution(size, np.pi, [0.0, BLOCK_TIME])
    states = next(chunks)[-1].copy()
    bare_a, bare_b = _readout(states, half)
    _, pairs = _exchanges(size)
    _rotate(states, pairs[1], left)
    _rotate(states, pairs[half - 2], right)
    mixed_a, mixed_b = _readout(states, half)
    return dict(bare_a=bare_a, bare_b=bare_b, mixed_a=mixed_a, mixed_b=mixed_b)
