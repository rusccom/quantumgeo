"""Maximum ideal contrasts over every placement of each receiver on a ring."""

from functools import lru_cache

import numpy as np

from ..active.parity.readout import rotations
from ..active.response import propagation
from .design import ERROR


@lru_cache(maxsize=1)
def indices(size):
    half = size // 2
    start = np.arange(half)
    last = start + np.arange(half)[:, None]
    left, right = rotations()
    return start, last, left[0], right[1]


def maxima(products):
    return np.max(abs(products), axis=1)


def mode_envelope(waves, first, last):
    u, v = waves
    u_sum = np.concatenate(([0.], np.cumsum(abs(u)**2)))
    v_sum = np.concatenate(([0.], np.cumsum(abs(v)**2)))
    a = u_sum[last + 1] - u_sum[first]
    b = v_sum[last + 1] - v_sum[first]
    return 2 * np.sqrt(np.max(a * b, axis=1))


def mixes(wave, row):
    return row[0] * wave[:-1] + row[1] * wave[1:]


def string_envelope(waves, first, last, left, right):
    u, v = waves
    ul, vl = mixes(u, left)[first], mixes(v, left)[first]
    ur, vr = mixes(u, right).conj(), mixes(v, right).conj()
    return 2 * maxima((ul * vr[last - 1] - vl * ur[last - 1]).real)


def at(size, time):
    first, last, left, right = indices(size)
    u, v = propagation(size, time)
    modes = mode_envelope((u, v), first, last)
    bare = 2 * maxima((u[first] * v.conj()[last[1:]] - v[first] * u.conj()[last[1:]]).real)
    pair = string_envelope((u, v), first, last[3:], left, right)
    return np.concatenate((modes, bare, pair))


def placement(waves, family, width):
    u, v = waves
    first, _, left, right = indices(len(u))
    last = first + width - 1
    if family in ("mode", "site"):
        sums = [np.convolve(abs(w)**2, np.ones(width), "valid")[first] for w in waves]
        value = 2 * np.sqrt(sums[0] * sums[1])
        return int(np.flatnonzero(value >= value.max() - ERROR / 10)[0])
    if family == "bare":
        values = (u[first] * v.conj()[last] - v[first] * u.conj()[last]).real
    else:
        ul, vl = mixes(u, left)[first], mixes(v, left)[first]
        ur, vr = mixes(u, right)[last - 1], mixes(v, right)[last - 1]
        values = (ul * vr.conj() - vl * ur.conj()).real
    return int(np.flatnonzero(abs(values) >= np.max(abs(values)) - ERROR / 20)[0])
