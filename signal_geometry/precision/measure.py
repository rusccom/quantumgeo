"""Two separate comparisons. The frozen probe and the decision on the XX pair."""

import itertools
import json

import numpy as np

from ..irregular.program import tree
from . import channel, physical
from .channel import BASE, PLAN

SOLUTIONS = BASE.parent / "results" / "irregular" / "solutions.json"


def frozen_gain(plan, bits, noise):
    edges, angles, width = plan
    return float(channel.evolve(width, edges, channel.snap(angles, bits), noise).sum())


def frozen():
    solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
    for entry in solutions:
        if entry["schedule"] != "rounds":
            continue
        width, error = entry["width"], entry["error"]
        edges, angles, reference = tree(width, error)
        for bits, delta in itertools.product(PLAN["bits"], PLAN["jitter"]):
            noise = channel.settings(error, delta)
            short = frozen_gain((edges, angles, width), bits, noise)
            long = frozen_gain((entry["edges"], np.array(entry["angles"]), width), bits, noise)
            yield dict(width=width, error=error, bits=bits, jitter=delta, tree=short, rounds=long,
                       bound=reference["optimum"], relative=long/short-1, win=long-short > 1e-7,
                       beats_bound=long-reference["optimum"] > 1e-7)


def comparison(case, info, outcomes):
    time, single, ideal = info
    tree_row, extra_row = outcomes
    fast = extra_row["total"] < tree_row["total"]
    return dict(**case, time=time, single=single["total"], tree=tree_row["total"],
                extended=extra_row["total"], ideal_tree=ideal["total"], bound=ideal["contrast"],
                extra_vs_tree=extra_row["total"]/tree_row["total"]-1,
                faster=fast, faster_than_ideal=extra_row["total"] < ideal["total"],
                beats_bound=extra_row["score"]-ideal["contrast"] > 1e-10,
                faster_than_site=min(tree_row["total"], extra_row["total"]) < single["total"])


def series(size, width, error):
    time, matrix = physical.signal(size, width)
    center = width//2
    single = physical.budget(time, 0, matrix[center, center].real)
    best = physical.optimum(matrix, error)
    ideal = physical.budget(time, (width+1)//2, best["bound"])
    for bits, jitter in itertools.product(PLAN["bits"], PLAN["jitter"]):
        case = dict(size=size, width=width, error=error, bits=bits, jitter=jitter)
        pairs = [physical.evaluate(case, (time, matrix), best, extra) for extra in (0, 1)]
        rows, programs = zip(*pairs, strict=True)
        yield comparison(case, (time, single, ideal), rows), rows, programs


def collect():
    costs, settings, solutions = [], [], []
    for case in itertools.product(PLAN["sizes"], PLAN["widths"], PLAN["noise"]):
        for result, rows, programs in series(*case):
            costs.append(result)
            settings.extend(rows)
            solutions.extend(programs)
    return dict(frozen=list(frozen()), costs=costs, settings=settings), solutions
