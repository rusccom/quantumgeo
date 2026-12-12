"""Evaluate the first arrival and the pair of directed arrivals separately."""

from ..winding.metrics import score
from .experiment import BASE, DESIGN, PLAN

METHODS = ("ring", "flux", "raw", "local", "first", "summed")
DIRECTIONS = ("right", "left")


def match(local, image):
    return (local is not None and image is not None
            and abs(local - image) <= BASE["relative_tolerance"] * image)


def available(row):
    return all(row["image_" + k] is not None for k in DIRECTIONS)


def pair(row, keys):
    return all(match(row[key], row["image_" + label]) for key, label in zip(keys, DIRECTIONS, strict=True))


def branch_counts(rows):
    pairs = [r for r in rows if available(r)]
    matched = sum(pair(r, DIRECTIONS) for r in pairs)
    channels = [(r[k], r["image_" + k]) for r in rows for k in DIRECTIONS]
    return dict(pairs=len(pairs), matched=matched,
                pair_pass=bool(pairs) and matched >= PLAN["pair_fraction"] * len(pairs),
                swapped=sum(pair(r, ("left", "right")) for r in pairs),
                raw_matched=sum(pair(r, ("raw_right", "raw_left")) for r in pairs),
                reference_signals=sum(b is not None for a, b in channels),
                missed=sum(a is None and b is not None for a, b in channels),
                unpaired=sum(a is not None and b is None for a, b in channels),
                middle=sum(r["image_middle"] is not None for r in rows),
                first_matches=sum(match(r["local"], r["first"]) for r in rows))


def compare(rows):
    line = dict(points=len(rows), **branch_counts(rows))
    for k in METHODS:
        line.update({f"{k}_{metric}": x for metric, x in score(rows, k).items()})
    density, local = line["ring_rmse"], line["local_rmse"]
    line["halved"] = density is not None and local is not None and density > 0 and local <= DESIGN["factor"] * density
    return line


def evaluate(rows):
    keys = ("new", "size", "amplitude", "epsilon", "stride", "primary")
    info = {k: rows[0][k] for k in keys}
    subsets = {"all": rows, "close": [r for r in rows if r["close"]], "other": [r for r in rows if not r["close"]]}
    return [dict(**info, group=k, **compare(subset)) for k, subset in subsets.items()]


def totals(scores):
    full = [r for r in scores if r["group"] == "all"]
    close = [r for r in scores if r["group"] == "close"]
    if not full or len(close) != len(full):
        raise ValueError("Expected both all-site and close-path comparisons")
    counts = ("points", "pairs", "matched", "pair_pass", "swapped", "raw_matched", "reference_signals",
              "missed", "unpaired", "middle", "first_matches")
    aggregate = {k: sum(r[k] for r in full) for k in counts}
    passed = {f"{k}_precise": sum(r[f"{k}_precise"] for r in full) for k in METHODS}
    return dict(cases=len(full), **aggregate, **passed,
                timing_all=passed["local_precise"] == len(full), direction_all=aggregate["pair_pass"] == len(full),
                close_halved=sum(r["halved"] for r in close), close_points=sum(r["points"] for r in close))


def sensitivity(scores):
    for new in (True, False):
        group = [r for r in scores if r["new"] == new]
        for epsilon, stride in sorted({(r["epsilon"], r["stride"]) for r in group}):
            entries = [r for r in group if (r["epsilon"], r["stride"]) == (epsilon, stride)]
            yield dict(new=new, epsilon=epsilon, stride=stride, primary=entries[0]["primary"], **totals(entries))
