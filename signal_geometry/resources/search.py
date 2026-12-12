"""Adaptive continuous-time bounds over all allowed receiver positions and lengths."""

import numpy as np
from scipy.special import betaincinv

from . import envelope
from .design import ERROR, PLAN, layout, selections, visibility

K = np.arange(1, (PLAN["max_copies"] + 1) // 2 + 1)
CUTS = 2 * betaincinv(K, K, PLAN["target"]) - 1
if not np.all(np.diff(CUTS) < 0):
    raise ArithmeticError("Majority quantiles must decrease")


def budgets(signal):
    counts = 2 * np.searchsorted(-CUTS, -signal) + 1
    return np.where(counts <= PLAN["max_copies"], counts, np.inf)


def lower_budgets(signal):
    counts = budgets(signal)
    missing = ~np.isfinite(counts)
    # The Hellinger affinity of N votes gives a bound even beyond the lookup table.
    threshold = 1 - (2 * PLAN["target"] - 1)**2
    bound = np.log(threshold) / np.log1p(-signal[missing]**2)
    counts[missing] = np.maximum(PLAN["max_copies"] + 2, bound)
    return counts


def best_index(cost, counts, grid, columns):
    minimum = np.min(cost[:, columns])
    if not np.isfinite(minimum):
        raise ArithmeticError("No feasible plan within the declared copy limit")
    t, j = np.nonzero(cost[:, columns] == minimum)
    j = columns[j]
    n = counts[t, j]
    order = np.lexsort((t, j, grid["width"][j], n * grid["gates"][j], n * grid["bits"][j]))
    return t[order[0]], j[order[0]]


def endpoints(times, distance):
    steps = np.diff(times)
    bound = np.maximum(distance[:-1], distance[1:]) + steps[:, None]**2 / 2 + ERROR
    return np.minimum(1., bound)


def candidate(arrays, grid, cols):
    times, counts, cost, lower = arrays
    t, j = best_index(cost, counts, grid, cols)
    optimistic = np.min(lower[:, cols], axis=1)
    price, floor = float(cost[t, j]), float(optimistic.min())
    result = dict(time=float(times[t]), index=int(j), copies=int(counts[t, j]), cost=price, lower=floor,
                  relative_gap=price / floor - 1, beyond_window_excluded=bool(price <= times[-1] + 1),
                  copy_cap_excluded=bool(price <= PLAN["max_copies"] + 2))
    return result, optimistic * (1 + PLAN["gap"]) < price


def costs(times, contrast, grid, scenario):
    visibility_factor = visibility(grid, scenario)
    overhead = 1 + scenario["tau"] * grid["depth"]
    counts = budgets((contrast - ERROR) * visibility_factor)
    lower_counts = lower_budgets(endpoints(times, contrast) * visibility_factor)
    price = counts * (times[:, None] + overhead)
    lower = lower_counts * (times[:-1, None] + overhead)
    return times, counts, price, lower


def review(times, contrast, grid, cases):
    results = []
    refine = np.zeros(len(times) - 1, dtype=bool)
    for name, scenario in cases:
        arrays = costs(times, contrast, grid, scenario)
        for group, cols in selections(grid, name):
            row, active = candidate(arrays, grid, cols)
            results.append(dict(scenario=name, **scenario, group=group, **row))
            refine |= active
    return results, refine


def solve(size, scenarios):
    grid = layout(size)
    cases = tuple(scenarios)
    times = np.arange(0., size / 2 + PLAN["initial_step"] / 2, PLAN["initial_step"])
    contrast = np.array([envelope.at(size, t) for t in times])
    for iteration in range(32):
        rows, refine = review(times, contrast, grid, cases)
        if not refine.any():
            stats = dict(size=size, samples=len(times), splits=iteration, min_step=float(np.min(np.diff(times))))
            return rows, stats
        extra = ((times[1:] + times[:-1]) / 2)[refine]
        times = np.concatenate((times, extra))
        contrast = np.vstack((contrast, [envelope.at(size, t) for t in extra]))
        order = np.argsort(times)
        times, contrast = times[order], contrast[order]
    raise ArithmeticError("Unable to bound continuous-time cost within tolerance")
