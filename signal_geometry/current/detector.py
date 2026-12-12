"""Directional peak selection from site-local observations only."""

import numpy as np

from ..detector import DETECTOR, PRIMARY, VARIANTS, peaks


def dominant(signal, eligible, step, threshold):
    start = 0
    while start + 2 < len(signal):
        time, confirmation, _ = peaks(signal[start:, None], step, threshold)
        if confirmation[0] < 0:
            break
        center = start + int(confirmation[0]) - 1
        if eligible[center]:
            return time[0] + start * step, center + 1
        start = center
    return np.nan, -1


def direction(channel, allowed, step, threshold, verify):
    result = []
    for signal, eligible in zip(channel.T, allowed.T, strict=True):
        time, index = dominant(signal, eligible, step, threshold)
        if verify and index >= 0:
            check = dominant(signal[:index + 1], eligible[:index + 1], step, threshold)
            if check != (time, index):
                raise ArithmeticError("Peak selection changed after its confirmation")
        result.append((time, index))
    return np.array(result).T


def detect(fields, variant):
    threshold, stride = VARIANTS[variant]
    step = DETECTOR["time_step"] * stride
    energy = fields["energy"][::stride]
    scaled = fields["current"][::stride] / fields["speed"]
    plus, minus = (energy + scaled) / 2, (energy - scaled) / 2
    right, ri = direction(plus, abs(plus) > abs(minus), step, threshold, variant == PRIMARY)
    left, li = direction(minus, abs(minus) > abs(plus), step, threshold, variant == PRIMARY)
    raw_right = peaks(plus, step, threshold)[0]
    raw_left = peaks(minus, step, threshold)[0]
    return dict(local=np.fmin(right, left), right=right, left=left,
                right_confirm=ri, left_confirm=li, raw=np.fmin(raw_right, raw_left),
                raw_right=raw_right, raw_left=raw_left, ring=peaks(energy, step, threshold)[0],
                flux=peaks(scaled, step, threshold)[0])
