"""Direct spin checks and small-ring enumeration without the position symmetry shortcut."""

import numpy as np

from ..active.front import PLAN as ACTIVE, preset
from ..active.parity.readout import results as parity_result
from ..active.response import coefficient, propagation
from . import circuit, envelope, modes
from .design import PLAN, designs
from .plans import baseline, sign_contrast


def complete_spin(size):
    zero = modes.perfect(size)
    points = [(1, size // 2 - 1, zero["time"]), (size - 2, 5, 2.1),
              (size // 4 - 1, 3, 1.8), (0, size // 2, 1.4)]
    for start, width, time in points:
        setup, _ = modes.validate(propagation(size, time), start, width)
        probs = circuit.spin_mean(size, time, setup["angle"], start, setup["mode"])
        expected = (1 + np.array([1., -1.]) * setup["signed"]) / 2
        error = float(np.max(abs(expected - probs)))
        if not error < 1e-9:
            raise ArithmeticError("Disagreement with the full spin evolution")
        yield dict(size=size, start=start, width=width, time=time,
                   occupied_a=float(probs[0]), occupied_b=float(probs[1]), error=error)


def direct(waves, family, start, width):
    position = start + np.arange(width)
    # Twisted translation when the interval crosses the seam.
    size = len(waves[0])
    section = tuple(v[position % size] * np.where(position < size, 1, -1) for v in waves)
    if family in ("bare", "pair"):
        return abs(sign_contrast(section, family))
    u, v = section
    setup = modes.optimal(section)
    cross = coefficient(setup["angle"]) * np.outer(u, v.conj())
    return float(np.max(abs(np.linalg.eigvalsh(cross + cross.conj().T))))


def enumeration(size):
    gaps = []
    for t in (1.55, 2.4, size / 3):
        actual = envelope.at(size, t)
        waves = propagation(size, t)
        for i, (family, width, *_) in enumerate(designs(size)):
            best = max(direct(waves, family, j, width) for j in range(size))
            gaps.append(abs(best - actual[i]))
    if max(gaps) > 1e-9:
        raise ArithmeticError("Incorrect placement maximum")
    return dict(size=size, max_error=float(max(gaps)))


def previous(size):
    old_site = baseline(size, "site")
    m = size // 4
    t, _ = preset(m)
    k = (2 * np.arange(size) + 1) * np.pi / size
    site = 2 * abs(np.mean(np.exp(1j * (k * m - t * np.cos(k)))))**2
    old_pair = baseline(size, "pair")
    expected = 2 * parity_result(size)["mixed"] - 1
    if max(abs(expected - old_pair["ideal"]), abs(site - old_site["ideal"])) > 1e-9:
        raise ArithmeticError("Failed to reproduce the fixed readouts")
    return old_site, old_pair


def controls():
    if ACTIVE["target"] != PLAN["target"]:
        raise ArithmeticError("Inconsistent target")
    small = (12, 16)
    return dict(spin=[r for size in small for r in complete_spin(size)],
                enumeration=[enumeration(size) for size in small])
