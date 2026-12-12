"""Fixed-width searches and checks against the optimal mode of one inward tree."""

import numpy as np

from . import checks, program, search
from .program import PLAN


def baseline(width, error):
    edges, angles, stats = program.tree(width, error)
    score = stats["optimum"]
    checks.measurement(width, error, edges, angles, score)
    ordered, start = program.rounds(width, edges, angles)
    embedded = -search.objective(start, ordered, width, error)[0]
    if abs(score - embedded) > 1e-9:
        raise ArithmeticError("The rounds schedule must contain the tree")
    return stats, dict(rounds=(ordered, start), nested=program.nested(width))


def optimize(key, config, reference):
    width, error, name = key
    edges, anchor = config
    angles, info = search.select(edges, anchor, width, error, name)
    derivative = checks.slope(anchor, (edges, width, error))
    if derivative > 1e-6:
        raise ArithmeticError("Gradient disagrees with directional derivative")
    stats = checks.measurement(width, error, edges, angles, info["score"])
    delta = stats["gain"] - reference["optimum"]
    case = dict(width=width, error=error, schedule=name)
    row = dict(**case, gates=len(edges), **reference, **stats, difference=delta,
               relative=delta / reference["optimum"], improved=delta > PLAN["improvement"],
               selected=info["selected"], gradient_error=derivative)
    starts = [dict(**case, start=k, **run) for k, run in enumerate(info["runs"])]
    solution = dict(**case, edges=edges, angles=angles.tolist())
    return row, starts, solution


def search_all():
    rows, runs, solutions = [], [], []
    for width in PLAN["widths"]:
        for error in PLAN["noise"]:
            reference, configs = baseline(width, error)
            for name in PLAN["schedules"]:
                row, starts, sol = optimize((width, error, name), configs[name], reference)
                rows.append(row)
                runs.extend(starts)
                solutions.append(sol)
    return rows, runs, solutions


def summary(rows, runs):
    wins = {name: sum(r["improved"] for r in rows if r["schedule"] == name) for name in PLAN["schedules"]}
    errors = {k: max(r[k] for r in rows) for k in ("gradient_error", "cross_error", "balance_error")}
    result = dict(cases=len(rows), optimizations=len(runs), iteration_limits=sum(r["limit"] for r in runs),
                  wins=wins, largest_relative=max(rows, key=lambda row: row["relative"]), errors=errors)
    if not np.all(np.isfinite(list(errors.values()))):
        raise ArithmeticError("Non-finite diagnostic")
    return result
