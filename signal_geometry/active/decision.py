"""Exact majority decision for fresh identical copies of the same unknown state."""

import numpy as np
from scipy.stats import binom, norm


def success(distance, copies):
    if copies <= 0 or copies % 2 == 0:
        raise ValueError("Only odd majority sizes need to be considered")
    return binom.sf(copies // 2, copies, (1 + distance) / 2)


def required(distance, target):
    if not .5 < target < 1 or not 0 <= distance <= 1:
        raise ValueError("Invalid accuracy or distance")
    if distance == 0:
        return None
    low, high = -1, 0
    while success(distance, 2 * high + 1) < target:
        high = 2 * high + 1
    while high - low > 1:
        mid = (low + high) // 2
        if success(distance, 2 * mid + 1) >= target:
            high = mid
        else:
            low = mid
    return 2 * high + 1


def forecast(distance, target):
    return float((norm.ppf(target) / distance)**2)


def first_crossings(time, distance, plan):
    times = {}
    for budget in plan["budgets"]:
        hits = np.flatnonzero(success(distance, budget) >= plan["target"])
        times[f"first_{budget}"] = float(time[hits[0]]) if len(hits) else None
    return times
