"""Descriptive analysis of timing errors after applying the registered criteria."""

from collections import Counter

from .experiment import BASE
from .metrics import DIRECTIONS, available, match, pair


def classify(row, key):
    value, target = row[key], row["image_" + key]
    if value is None:
        return "missing"
    if match(value, target):
        return "within"
    return "early" if value < target else "late"


def error_order(rows):
    pairs = [r for r in rows if available(r)]
    first, second = Counter(), Counter()
    for row in pairs:
        earlier, later = sorted(DIRECTIONS, key=lambda k: row["image_" + k])
        first[classify(row, earlier)] += 1
        second[classify(row, later)] += 1
    return dict(pairs=len(pairs), earlier=dict(first), later=dict(second))


def sample(rows):
    return next(r for r in rows if (r["size"], r["amplitude"], r["r"]) == (80, .3, 30))


def describe(rows):
    earlier = [r for r in rows if r["image_right"] is not None or r["image_left"] is not None]
    pairs = [r for r in rows if available(r)]
    return dict(note="Разбор после основного сравнения. Порядок задаётся пиками двух образов на кольце 3L.",
                tolerance=BASE["relative_tolerance"], example=sample(rows),
                first_with_reference=len(earlier), ordered=error_order(rows),
                close=error_order([r for r in rows if r["close"]]),
                pair_matches=sum(pair(r, DIRECTIONS) for r in pairs),
                first_matches=sum(match(r["local"], r["first"]) for r in earlier))
