"""Preset Airy readout and a separate search on the declared time grid."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ai_zeros, airy, jn_zeros, jv

from ..detector import peaks
from . import decision
from .response import contrast, propagation, receivers

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
AIRY_ROOT = float(ai_zeros(1)[1][0])
BLOCK_TIME = float(jn_zeros(0, 1)[0])


def preset(m):
    t = m - AIRY_ROOT * (m / 2)**(1 / 3)
    leading = 2 * (2 / m)**(2 / 3) * airy(AIRY_ROOT)[0]**2
    return t, float(leading)


def images(m, time):
    """Quarter-ring propagator, omitting a shared phase (-i)^m."""
    wave = np.zeros_like(time, dtype=float)
    for winding in range(-3, 4):
        order = m + 4 * m * winding
        wave += (-1)**winding * jv(order, time)
    return wave


def curve(size):
    m = size // 4
    step = PLAN["step"]
    time = np.arange(round(2 * m / step) + 1) * step
    distance = 2 * images(m, time)**2
    if not np.all(np.isfinite(distance)) or np.max(distance) > 1:
        raise ArithmeticError("Invalid probability contrast")
    return time, distance


def peak(size, distance):
    time, confirmation, _ = peaks(distance[:, None], PLAN["step"], PLAN["peak_threshold"])
    if confirmation[0] < 0:
        raise ArithmeticError("No resolved peak on the declared grid")
    actual = -contrast(propagation(size, time[0]), np.pi / 2)[size // 4]
    return float(time[0]), float(actual)


def decisions(distance, leading):
    target = PLAN["target"]
    copies = decision.required(distance, target)
    chance = float(decision.success(distance, copies))
    previous = float(decision.success(distance, copies - 2)) if copies > 1 else .5
    if not previous < target <= chance:
        raise ArithmeticError("Copy count does not bracket the decision threshold")
    return dict(single=(1 + distance) / 2, copies=copies, success=chance, previous_odd=previous,
                copies_estimate=decision.forecast(leading, target))


def measure(size):
    time, distance = curve(size)
    m = size // 4
    chosen, leading = preset(m)
    peak_time, height = peak(size, distance)
    actual = float(-contrast(propagation(size, chosen), np.pi / 2)[m])
    if not 0 < actual <= 1:
        raise ArithmeticError("The fixed decision sign is incorrect")
    row = dict(size=size, m=m, preset_time=chosen, leading=leading, contrast=actual,
               peak_time=peak_time, height=height, shift=peak_time - m, **decisions(actual, leading))
    row.update(time_error=abs(chosen - peak_time) / peak_time, height_error=abs(leading - height) / height,
               copies_error=abs(row["copies_estimate"] - row["copies"]) / row["copies"])
    row.update(decision.first_crossings(time, distance, PLAN))
    return row


def intervals(row):
    size = row["size"]
    data = {"size": size, "spins": size // 2 - 1}
    for key, t in (("front", row["preset_time"]), ("fixed", BLOCK_TIME)):
        values = receivers(size, t)
        data.update({f"{key}_{name}": val for name, val in values.items()})
    return data
