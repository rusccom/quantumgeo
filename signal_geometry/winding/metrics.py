"""Score all receivers, including those without a resolved peak."""

import numpy as np

from .experiment import BASE, DESIGN

NAMES = tuple(DESIGN["quantities"])


def score(rows, name):
    times = [r[name] for r in rows]
    missing = times.count(None)
    if missing or not rows:
        return dict(missing=missing, rmse=None, relative=None, precise=False)
    difference = np.subtract(times, [r["prediction"] for r in rows])
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    relative = float(rmse / np.mean(times))
    return dict(missing=0, rmse=rmse, relative=relative, precise=relative <= BASE["relative_tolerance"])


def group(rows):
    line = dict(count=len(rows))
    for name in NAMES:
        line.update({f"{name}_{k}": v for k, v in score(rows, name).items()})
    original = line["ring_rmse"]
    for k in ("sum", "first"):
        error = line[f"{k}_rmse"]
        complete = original is not None and error is not None
        line[f"{k}_halved"] = complete and original > 0 and error <= DESIGN["factor"] * original
    return line


def evaluate(rows):
    yield {"group": "all", **group(rows)}
    yield {"group": "close", **group([r for r in rows if r["close"]])}
    yield {"group": "other", **group([r for r in rows if not r["close"]])}


def summary(scores, new):
    selected = [r for r in scores if r["new"] == new]
    close = [r for r in selected if r["group"] == "close"]
    full = [r for r in selected if r["group"] == "all"]
    if not close or not all(r["count"] > 0 for r in close):
        raise ValueError("No close paths to compare")
    halves = {k: sum(r[f"{k}_halved"] for r in close) for k in ("sum", "first")}
    return dict(cases=len(close), close_points=sum(r["count"] for r in close),
                close_halved=halves, close_all_pass={k: v == len(close) for k, v in halves.items()},
                all_far_precise={k: sum(r[f"{k}_precise"] for r in full) for k in NAMES},
                all_far_missing={k: sum(r[f"{k}_missing"] for r in full) for k in NAMES})
