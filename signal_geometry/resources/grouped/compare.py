"""Compare simultaneous readout and gate errors with and without parity compression."""

import json
from itertools import product
from pathlib import Path

from ...active.decision import required
from ...active.parity.readout import BLOCK_TIME, results
from .. import plans, search
from ..design import ERROR, PLAN, visibility
from .circuit import schedule

RULE = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def conditions():
    for p, eta in product(RULE["p"], RULE["eta"]):
        yield f"p={p:g},eta={eta:g}", dict(p=p, eta=eta, tau=RULE["tau"])


def references():
    for size in RULE["sizes"]:
        choices, stats = search.solve(size, conditions())
        for choice in choices:
            yield {**stats, **plans.realize(size, choice)}


def arrangement(width, groups):
    layers, outputs = schedule(width, groups)
    return dict(bits=len(outputs), depth=1 + len(layers), gates=2 + sum(map(len, layers)))


def settings(row):
    info = results(row["size"])
    width = info["measured"]
    common = dict(size=row["size"], p=row["p"], eta=row["eta"], tau=row["tau"], time=BLOCK_TIME,
                  width=width, ideal=2 * info["mixed"] - 1)
    for count in range(1, width + 1):
        scheme = {**common, **arrangement(width, count)}
        distance = scheme["ideal"] * visibility(scheme, row)
        copies = required(distance, PLAN["target"])
        yield {**scheme, **plans.totals(scheme, distance, copies)}


def rank(row):
    return row["cost"], row["total_readings"], row["total_gates"], row["bits"]


def judge(chosen, ref):
    if chosen["cost"] < ref["lower"]:
        return "grouped"
    if chosen["cost"] > ref["cost"]:
        return "original"
    return "unresolved"


def compare(row):
    candidates = list(settings(row))
    chosen, direct = min(candidates, key=rank), candidates[-1]
    baseline = plans.baseline(row["size"], "pair")
    expected = baseline["ideal"] * visibility(baseline, row)
    if abs(expected - direct["contrast"]) > ERROR or direct["gates"] != 2 or direct["depth"] != 1:
        raise ArithmeticError("Full readout differs from the original protocol")
    if row["eta"] >= 2 * row["p"] and chosen["bits"] != direct["bits"]:
        raise ArithmeticError("Gate noise should eliminate the benefit of compression")
    return dict(**chosen, direct_copies=direct["copies"], direct_cost=direct["cost"],
                reference_family=row["family"], reference_width=row["width"], reference_copies=row["copies"],
                reference_lower=row["lower"], reference_cost=row["cost"], winner=judge(chosen, row),
                ratio_low=row["lower"] / chosen["cost"], ratio_high=row["cost"] / chosen["cost"],
                anytime_ratio_low=min(row["lower"], row["size"] / 2 + 1) / chosen["cost"],
                outside_excluded=min(row["cost"], chosen["cost"]) <= row["size"] / 2 + 1)
