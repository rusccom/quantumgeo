"""Additional width comparison, with the original three widths kept separate."""

import itertools
import json

from . import measure
from .channel import BASE, PLAN

FOLLOWUP = json.loads((BASE / "followup.json").read_text(encoding="utf-8"))
PARITY = json.loads((BASE / "parity.json").read_text(encoding="utf-8"))
KEYS = ("size", "error", "bits", "jitter")


def key(row):
    return tuple(row[k] for k in KEYS)


def select(group, widths):
    subset = [row for row in group if row["width"] in widths]
    if sorted(row["width"] for row in subset) != widths:
        raise ArithmeticError("Missing or repeated width")
    result = {}
    for family in ("tree", "extended", "ideal_tree"):
        row = min(subset, key=lambda x: (x[family], x["width"]))
        result[family] = row[family]
        result[family+"_width"] = row["width"]
    return result


def compare(group, widths):
    initial = select(group, PLAN["widths"])
    full = select(group, widths)
    return dict(zip(KEYS, key(group[0]), strict=True)) | dict(
        initial_tree=initial["tree"], initial_extended=initial["extended"],
        initial_faster=initial["extended"] < initial["tree"], **full,
        faster=full["extended"] < full["tree"], faster_than_ideal=full["extended"] < full["ideal_tree"],
        relative=full["extended"]/full["tree"]-1)


def compare_widths(rows, widths, details):
    results = []
    for _, group in itertools.groupby(sorted(rows, key=key), key=key):
        subset = list(group)
        row = compare(subset, widths)
        for extra, field in enumerate(("tree", "extended")):
            metrics, _ = details[key(row), row[field+"_width"], extra]
            row[field+"_copies"] = metrics["copies"]
            row[field+"_contrast"] = metrics["contrast"]
        results.append(row)
    return results


def additional(widths, details):
    results = []
    for case in itertools.product(PLAN["sizes"], widths, PLAN["noise"]):
        for cost, rows, programs in measure.series(*case):
            results.append(cost)
            for entry, program in zip(rows, programs, strict=True):
                details[key(cost), cost["width"], entry["extra"]] = (entry, program)
    return results


def selected(rows, details):
    for row in rows:
        for extra, field in enumerate(("tree", "extended")):
            yield details[key(row), row[field+"_width"], extra]


def evaluate(tables, programs):
    pairs = zip(tables["settings"], programs, strict=True)
    details = {(key(e), e["width"], e["extra"]): (e, p) for e, p in pairs}
    widths = sorted(set(FOLLOWUP["widths"]) - set(PLAN["widths"]))
    tables["additional"] = additional(widths, details)
    even = tables["costs"] + tables["additional"]
    tables["widths"] = compare_widths(even, FOLLOWUP["widths"], details)
    tables["odd"] = additional(PARITY["widths"], details)
    widths = sorted(PARITY["widths"] + FOLLOWUP["widths"])
    tables["all_widths"] = compare_widths(even + tables["odd"], widths, details)
    return list(selected(tables["all_widths"], details))
