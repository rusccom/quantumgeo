from itertools import combinations

import numpy as np

from .arrival import unfold


def direct_quartets(curve, gap):
    distance = unfold(curve)
    failed, worst, total = 0, 0., 0
    for a, b, c, d in combinations(range(len(distance)), 4):
        if min(b - a, c - b, d - c, len(distance) + a - d) < gap:
            continue
        ab, ac, ad, bc, bd, cd = distance[[b - a, c - a, d - a, c - b, d - b, d - c]] ** 2
        opposites = [ab + cd, ac + bd, ad + bc]
        ratio = max(opposites) / (sum(opposites) - max(opposites))
        total += 1
        failed += int(ratio > 1 + 1e-9)
        worst = max(worst, ratio)
    return total, failed, worst


def confirm_small_quartets(tables):
    profiles = [row for row in tables["profiles"] if row["size"] == 12 and row["delta"] == 0]
    samples = [row for row in tables["geometry"] if row["size"] == 12 and row["delta"] == 0]
    for row in samples:
        curve = np.array([profile[row["metric"] + "_normalized"] for profile in profiles])
        total, failed, worst = direct_quartets(curve, 1)
        coarse = direct_quartets(curve, row["min_gap_coarse"])
        if (total, failed) != (row["quartets"], row["quartet_violations"]):
            raise ArithmeticError("Quartet counts disagree with direct enumeration")
        if coarse[:2] != (row["coarse_quartets"], row["coarse_violations"]):
            raise ArithmeticError("Coarse quartet counts disagree with direct enumeration")
        if max(abs(worst - row["quartet_worst"]), abs(coarse[2] - row["coarse_worst"])) > 1e-12:
            raise ArithmeticError("Quartet extrema disagree with direct enumeration")
    return True
