"""Compare both rules on identical rings, preserving unmatched detections."""

from ...winding.metrics import score
from ..diagnostics import error_order
from ..metrics import DIRECTIONS, available, branch_counts, pair


def substitute(r):
    return dict(r, right=r["held_right"], left=r["held_left"], local=r["held"])


def results(rows):
    counts = branch_counts(rows)
    later = error_order(rows)["later"]
    names = ("matched", "pair_pass", "missed", "unpaired", "first_matches")
    return dict(**{k: counts[k] for k in names}, **score(rows, "local"),
                later_early=later.get("early", 0), later_missing=later.get("missing", 0))


def compare(rows):
    previous = results(rows)
    held = results([substitute(r) for r in rows])
    pairs = [r for r in rows if available(r)]
    old = {r["r"] for r in pairs if pair(r, DIRECTIONS)}
    new = {r["r"] for r in pairs if pair(substitute(r), DIRECTIONS)}
    keys = ("new", "size", "amplitude", "epsilon", "stride", "primary")
    params = {k: rows[0][k] for k in keys}
    before = {f"base_{k}": value for k, value in previous.items()}
    after = {f"held_{k}": value for k, value in held.items()}
    return dict(**params, points=len(rows), pairs=len(pairs), **before, **after,
                gained=len(new - old), lost=len(old - new), improved=len(new) > len(old),
                joint=held["pair_pass"] and held["precise"])


def aggregate(group):
    fields = ("matched", "pair_pass", "precise", "missed", "unpaired", "missing", "first_matches",
              "later_early", "later_missing")
    names = ["points", "pairs", "gained", "lost", "improved", "joint"]
    names.extend(f"{k}_{f}" for k in ("base", "held") for f in fields)
    counts = {k: sum(r[k] for r in group) for k in names}
    return dict(cases=len(group), **counts, all_pass=bool(group) and counts["joint"] == len(group))


def sensitivity(scores):
    for new in (True, False):
        group = [r for r in scores if r["new"] == new]
        for epsilon, stride in sorted({(r["epsilon"], r["stride"]) for r in group}):
            entries = [r for r in group if (r["epsilon"], r["stride"]) == (epsilon, stride)]
            yield dict(new=new, epsilon=epsilon, stride=stride, primary=entries[0]["primary"], **aggregate(entries))
