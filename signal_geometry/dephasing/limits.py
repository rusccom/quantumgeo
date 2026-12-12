"""Three sufficient conditions for a constant bound on a one-bit detector."""

import math

import numpy as np


def schedule(width, layers):
    last = np.full(width, -1, dtype=int)
    visits = np.zeros(width - 1, dtype=int)
    longest = 0
    for step, (left, _) in enumerate(layers):
        if left.min() < 0 or left.max() >= width - 1 or np.any(np.diff(left) < 2):
            raise ValueError("Invalid nearest-neighbor layer")
        active = (left[:, None] + np.arange(2)).ravel()
        longest = max(longest, int(step - last[active].min() - 1))
        last[active] = step
        visits[left] += 1
    idle = max(longest, int(len(layers) - last.min() - 1))
    return dict(layers=len(layers), gates=int(visits.sum()), max_visits=int(visits.max()), coverage=idle + 1)


def angle_ratio(error):
    x = (1 - error)**2
    if x >= math.sqrt(2) - 1:
        return None
    return math.sqrt(x * (1 + x) / (1 - x))


def certificates(costs, error):
    ratio = angle_ratio(error)
    span = None if ratio is None else 1 + 2 / (1 - ratio)
    loss = error * (2 - error)
    regular = 2 * costs["coverage"] / loss if loss else None
    radius = math.ceil(64 * costs["max_visits"] / loss) if loss else None
    transfer = 8 * (2 * radius + 1) if loss else None
    return dict(span_bound=span, coverage_bound=regular, transfer_bound=transfer)


def validate(stats, bounds):
    if stats["gain"] > stats["mass"] + 1e-8:
        raise ArithmeticError("Gain exceeds absolute sum")
    for key, bound in bounds.items():
        value = stats["gain"] if key == "transfer_bound" else stats["mass"]
        if bound is not None and value > bound + 1e-8:
            raise ArithmeticError(f"Exceeded {key}")
