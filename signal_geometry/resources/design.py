"""All feasible receiver geometries and one-factor resource scenarios."""

import json
from pathlib import Path

import numpy as np

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
BASE = PLAN["primary"]
ERROR = 1e-10


def scenarios():
    yield "primary", BASE
    for key in BASE:
        for value in PLAN["other_" + key]:
            yield f"{key}={value:g}", {**BASE, key: value}


def designs(size):
    half = size // 2
    yield ("site", 1, 0, 0, 1)
    for width in range(2, half + 1):
        yield ("mode", width, width - 1, (width + 1) // 2, 1)
    for width in range(2, half + 1):
        yield ("bare", width, 0, 0, width)
    for width in range(4, half + 1):
        yield ("pair", width, 2, 1, width)


def layout(size):
    names = ("family", "width", "gates", "depth", "bits")
    return dict(zip(names, map(np.array, zip(*designs(size))), strict=True))


def selections(grid, case):
    yield "all", np.arange(len(grid["width"]))
    if case != "primary":
        return
    for family in PLAN["families"]:
        yield family, np.flatnonzero(grid["family"] == family)
    for cap in (4, 16, 64):
        if cap < max(grid["width"]):
            yield f"width<={cap}", np.flatnonzero(grid["width"] <= cap)


def visibility(grid, scenario):
    return (1 - 2 * scenario["p"])**grid["bits"] * (1 - scenario["eta"])**grid["gates"]
