"""Reconstruct selected receivers from the published tables, without a new search."""

import csv
import json
from pathlib import Path

import numpy as np

from geometry_prediction.reporting import digest

from ..active.response import propagation
from ..resources import modes

BASE = Path(__file__).resolve().parent
RULE = json.loads((BASE / "protocol.json").read_text(encoding="utf-8"))
TABLES = BASE.parent / "results/resources"
TARGET = RULE["target"]


def frozen(name):
    path = TABLES / name
    if digest(path) != RULE["tables"][name]:
        raise ArithmeticError(f"Unexpected receiver table: {name}")
    with path.open(encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            yield record


def from_table(source, row):
    integer = ("size", "width", "bits", "copies", "depth", "gates")
    real = ("p", "eta", "time", "ideal", "cost")
    common = {**{k: int(row[k]) for k in integer}, **{k: float(row[k]) for k in real}}
    if source == "grouped":
        return dict(source=source, family=source, start=1, angle=float(np.pi), on_one="A", **common)
    return dict(source=source, family=row["family"], start=int(row["start"]),
                angle=float(row["angle"]), on_one=row["on_one"], **common)


def perfect(size, p):
    cfg = modes.perfect(size)
    waves = propagation(size, cfg["time"])
    label = "A" if modes.local(waves, 1, cfg["width"])["signed"] > 0 else "B"
    price = 1 + cfg["time"] + cfg["depth"]
    return dict(source="perfect", family="mode", size=size, start=1, width=cfg["width"], time=cfg["time"],
                angle=cfg["angle"], on_one=label, bits=1, gates=cfg["gates"], depth=cfg["depth"],
                copies=1, cost=price, p=p, eta=None, ideal=1.)


def receivers():
    for source in ("joint", "grouped"):
        for record in frozen(source + ".csv"):
            yield from_table(source, record)
    for size in RULE["sizes"]:
        for p in RULE["readout"]:
            yield perfect(size, p)
