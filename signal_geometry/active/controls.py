"""Cross-check site probabilities, spin reductions, and an independent spectral formula."""

import numpy as np

from . import spin_reference
from .front import BLOCK_TIME, images
from .response import block, contrast, propagation


def check(errors):
    if not all(np.isfinite(v) and v < 1e-9 for v in errors.values()):
        raise ArithmeticError(f"Unresolved comparison: {errors}")
    return errors


def full_space(size, angle):
    m = size // 4
    time = np.linspace(0, 2 * m, 17)
    reference = spin_reference.reference(size, angle, time)
    waves = [propagation(size, t) for t in time]
    signal = np.array([contrast(w, angle) for w in waves])
    probs = np.stack((1 + signal, 1 - signal)) / 2
    errors = dict(occupations=float(np.max(abs(reference - probs))))
    for key, sites in (("pair", slice(m, m + 2)), ("broad", slice(1, 2 * m))):
        observed = spin_reference.block_distance(size, angle, time, range(sites.start, sites.stop))
        predicted = [block(w, angle, sites) for w in waves]
        errors[key] = float(np.max(abs(predicted - observed)))
    return dict(size=size, angle_pi=float(angle / np.pi), **check(errors))


def simultaneous(size, time):
    m = size // 2
    u, v = propagation(size, time)
    initial = np.array([[0, -1j], [1j, 0]])
    pulse = np.diag(np.exp(-1j * np.full(2, np.pi / 2)))
    delta = pulse @ initial @ pulse.conj().T - initial
    vectors = np.stack((u, v), axis=1)
    if abs(u[m]) > 1e-9:
        raise ArithmeticError("Destructive interference at the antipode failed")
    return float(np.max(abs(np.sum((vectors @ delta) * vectors.conj(), axis=1))))


def spectral(row):
    m, size = row["m"], row["size"]
    times = np.r_[np.linspace(0, 2 * m, 17), row["preset_time"], row["peak_time"], BLOCK_TIME]
    samples = [propagation(size, t) for t in times]
    components = np.array([w[0][m] for w in samples])
    error = np.max(abs(components - (-1j)**(m % 4) * images(m, times)))
    pulse = np.array([contrast(w, np.pi / 2) for w in samples])
    reverse = np.array([contrast(w, -np.pi / 2) for w in samples])
    pi = np.array([contrast(w, np.pi) for w in samples])
    zero = np.array([contrast(w, 0.) for w in samples])
    errors = dict(bessel=float(error), no_kick=float(np.max(abs(zero))), pi=float(np.max(abs(pi))),
                  reverse=float(np.max(abs(pulse + reverse))), total=float(np.max(abs(pulse.sum(axis=1)))),
                  quarter=float(np.max(abs(pulse[:, m] + 2 * abs(components)**2))),
                  reflection=float(np.max(abs(pulse[:, m] + pulse[:, 3 * m]))),
                  source=float(np.max(abs(pulse[:, [0, 2 * m]]))),
                  simultaneous=simultaneous(size, row["preset_time"]))
    return dict(size=size, **check(errors))
