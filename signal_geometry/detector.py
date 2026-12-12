"""Fixed-resolution detection with one sample of confirmation latency."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from geometry_prediction.prediction import interval

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
DETECTOR = PLAN["detector"]
VARIANTS = tuple(product(DETECTOR["thresholds"], DETECTOR["strides"]))
PRIMARY = VARIANTS.index((DETECTOR["epsilon"], DETECTOR["primary_stride"]))


def positions(size):
    near = interval(size, "calibration")
    far = interval(size, "prediction")
    return np.concatenate((near, far)), len(near)


def peaks(signal, step, threshold):
    y = np.abs(signal)
    left, center, right = y[:-2], y[1:-1], y[2:]
    valid = (center >= threshold) & (center > left) & (center >= right)
    hit = valid.any(axis=0)
    i = valid.argmax(axis=0) + 1
    j = np.arange(y.shape[1])
    before, apex, after = y[i - 1, j], y[i, j], y[i + 1, j]
    curvature = (apex - before) + (apex - after)
    offset = np.divide(0.5 * (after - before), curvature, out=np.zeros_like(apex), where=hit)
    if np.any(np.abs(offset) > 0.50000001):
        raise ArithmeticError("Interpolated peak outside the local half-step")
    arrival = np.where(hit, step * (i + offset), np.nan)
    return arrival, np.where(hit, i + 1, -1), np.where(hit, apex, np.nan)


def scan(time, signal):
    if not np.isfinite(signal).all() or len(time) != len(signal):
        raise ArithmeticError("Invalid signal")
    dt = DETECTOR["time_step"]
    if not np.allclose(time, dt * np.arange(len(time)), rtol=0., atol=1e-11):
        raise ArithmeticError("Unexpected time grid")
    rows = [peaks(signal[::stride], dt * stride, eps) for eps, stride in VARIANTS]
    return np.array(rows)


def prefix_error(signal, measured):
    step = DETECTOR["time_step"]
    expected, confirmations, _ = measured[PRIMARY]
    errors = [0.]
    for col in np.flatnonzero(confirmations >= 0):
        cutoff = int(confirmations[col]) + 1
        found = peaks(signal[:cutoff, col:col + 1], step, DETECTOR["epsilon"])[0][0]
        if not np.isfinite(found):
            raise ArithmeticError("Missing peak on a confirmed prefix")
        errors.append(float(abs(found - expected[col])))
    return max(errors)
