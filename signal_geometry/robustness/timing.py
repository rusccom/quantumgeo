"""Bound the worst signed contrast for a common systematic timing offset."""

from functools import lru_cache

from ..active import decision
from .channel import response
from .settings import RULE, TARGET

PAD = RULE["allowance"]


def bracket(signal, center, radius):
    times = [center - radius, center + radius]
    for _ in range(32):
        points = [(signal(t), t) for t in times]
        value, t_min = min(points)
        bounds = [min(a, b) - (y - x)**2 / 2 for (a, x), (b, y) in zip(points, points[1:])]
        lower, upper = max(-1., min(bounds) - PAD), min(1., value + PAD)
        if lower > upper:
            raise ArithmeticError("Unphysical contrast")
        if upper - lower <= RULE["gap"]:
            return dict(lower=lower, upper=upper, sampled_shift=t_min - center, samples=len(times))
        gaps = zip(times, times[1:], bounds)
        extra = [(a + b) / 2 for a, b, d in gaps if d - PAD < upper - RULE["gap"]]
        times = sorted(times + extra)
    raise ArithmeticError("Unresolved minimum")


def repeats(distance):
    if distance <= 0:
        raise ArithmeticError("Frozen labels cannot reach target")
    count = decision.required(distance, TARGET)
    before = decision.success(distance, count - 2) if count > 1 else .5
    if not before < TARGET <= decision.success(distance, count):
        raise ArithmeticError("Failed binomial threshold check")
    return count


def performance(plan, limits):
    low, high = limits["lower"], limits["upper"]
    n = plan["copies"]
    worst = float(decision.success(low, n))
    best = float(decision.success(high, n))
    result = "pass" if worst >= TARGET else ("fail" if best < TARGET else "uncertain")
    few, enough = repeats(high), repeats(low)
    unit = 1 + plan["time"] + plan["depth"]
    return dict(success_low=worst, success_high=best, result=result, n_low=few, n_high=enough,
                cost_low=unit * few, cost_high=unit * enough)


def evaluate(plan, channel, error):
    center = plan["time"]
    signal = lru_cache(maxsize=None)(response(plan, channel, error))
    for radius in RULE["radii"]:
        limits = bracket(signal, center, radius)
        yield dict(**plan, channel=channel, error=error, radius=radius,
                   **limits, **performance(plan, limits))


def grid_check(plan, channel, error, rows):
    signal = response(plan, channel, error)
    largest = 0.
    for row in rows:
        center, radius = plan["time"], row["radius"]
        offsets = (radius * i / 32 for i in range(-32, 33)) if radius else (0.,)
        sampled = min(signal(center + offset) for offset in offsets)
        if sampled < row["lower"] - PAD:
            raise ArithmeticError("Grid sample below the lower bound")
        largest = max(largest, sampled - row["lower"])
    return largest
