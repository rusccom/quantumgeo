"""Keep the original copy budget separate from the cost of restoring the target."""

from collections import Counter
from itertools import product

from .settings import RULE
from .timing import evaluate, grid_check


def collect(plans):
    rows, grid_error = [], 0.
    for plan, channel, error in product(plans, RULE["channels"], RULE["errors"]):
        cases = list(evaluate(plan, channel, error))
        grid_error = max(grid_error, grid_check(plan, channel, error, cases))
        rows.extend(cases)
    return rows, grid_error


def primary(r):
    focus = RULE["focus"]
    return (r["error"] == focus["error"] and r["radius"] == focus["radius"]
            and r["eta"] in (None, focus["eta"]))


def rank(joint, grouped):
    if grouped["cost_high"] < joint["cost_low"]:
        return "grouped"
    if joint["cost_high"] < grouped["cost_low"]:
        return "joint"
    return "unresolved"


def pairs(rows):
    names = ("size", "p", "eta", "channel", "error", "radius")
    indexed = {}
    for r in rows:
        if r["source"] != "perfect":
            key = tuple(r[k] for k in names)
            indexed.setdefault(key, {})[r["source"]] = r
    for key, candidates in indexed.items():
        joint, grouped = candidates["joint"], candidates["grouped"]
        old = min(candidates, key=lambda source: candidates[source]["cost"])
        yield dict(zip(names, key, strict=True), prior=old, now=rank(joint, grouped),
                   family=joint["family"], groups=grouped["bits"], joint_n=joint["n_high"],
                   grouped_n=grouped["n_high"], joint_time=joint["cost_high"], grouped_time=grouped["cost_high"],
                   ratio_low=joint["cost_low"] / grouped["cost_high"],
                   ratio_high=joint["cost_high"] / grouped["cost_low"])


def overview(rows, comparisons):
    for channel in RULE["channels"]:
        selected = [r for r in rows if primary(r) and r["channel"] == channel]
        matches = [r for r in comparisons if primary(r) and r["channel"] == channel]
        outcomes = {s: dict(Counter(r["result"] for r in selected if r["source"] == s))
                    for s in ("joint", "grouped", "perfect")}
        yield dict(channel=channel, original_N=outcomes, restored_winners=dict(Counter(r["now"] for r in matches)),
                   same_faster_plan=sum(r["prior"] == r["now"] for r in matches), comparisons=len(matches))
