"""Translate a time bound into a reproducible physical choice and a majority decision."""

import numpy as np

from ..active import decision
from ..active.front import BLOCK_TIME, preset
from ..active.parity.readout import rotations
from ..active.response import propagation
from . import envelope, modes
from .design import BASE, ERROR, PLAN, designs, visibility


def sign_contrast(section, family):
    left, right = rotations() if family == "pair" else (np.eye(2), np.eye(2))
    u, v = section
    cross = 2j * (np.outer(u[:2], v[-2:].conj()) - np.outer(v[:2], u[-2:].conj()))
    return float((left[0] @ cross @ right[1].conj()).imag)


def measurement(waves, family, start, width):
    if family in ("mode", "site"):
        cfg, output = modes.validate(waves, start, width)
        label = "A" if cfg["signed"] > 0 else "B"
        return dict(angle=cfg["angle"], output=output, ideal=abs(cfg["signed"]), on_one=label)
    signal = sign_contrast(modes.section(waves, start, width), family)
    return dict(angle=float(np.pi), output=None, ideal=abs(signal), on_one="A" if signal > 0 else "B")


def verify_decision(distance, copies):
    chance = float(decision.success(distance, copies))
    previous = float(decision.success(distance, copies - 2)) if copies > 1 else .5
    if not previous < PLAN["target"] <= chance:
        raise ArithmeticError(f"Unverified copy count: {copies}, {distance}, {chance}, {previous}")
    return dict(success=chance, previous_odd=previous)


def totals(row, distance, copies):
    wait = copies * row["time"]
    layers = copies * row["depth"]
    price = copies + wait + layers * row["tau"]
    return dict(copies=copies, total_readings=copies * row["bits"], total_gates=copies * row["gates"],
                total_wait=wait, total_layers=layers, cost=price, contrast=distance,
                single=(1 + distance) / 2, **verify_decision(distance, copies))


def realize(size, outcome):
    t, j = outcome["time"], outcome["index"]
    family, width, gates, depth, bits = list(designs(size))[j]
    waves = propagation(size, t)
    start = envelope.placement(waves, family, width)
    config = measurement(waves, family, start, width)
    if abs(config["ideal"] - envelope.at(size, t)[j]) > ERROR:
        raise ArithmeticError("Chosen setting does not reproduce the envelope")
    row = dict(size=size, family=family, start=start, width=width, bits=bits, gates=gates, depth=depth,
               **outcome, **config)
    score = totals(row, row["ideal"] * visibility(row, row), row["copies"])
    if abs(score["cost"] - outcome["cost"]) > ERROR or outcome["relative_gap"] > PLAN["gap"] + ERROR:
        raise ArithmeticError("Unverified cost")
    row.update(score)
    del row["index"]
    return row


def baseline(size, family):
    m = size // 4
    site = family == "site"
    time = preset(m)[0] if site else BLOCK_TIME
    start, width = (m, 1) if site else (1, 2 * m - 1)
    cfg = measurement(propagation(size, time), family, start, width)
    row = dict(size=size, family=family, start=start, width=width, bits=width, time=time,
               gates=0 if site else 2, depth=0 if site else 1, **BASE, **cfg)
    distance = row["ideal"] * visibility(row, BASE)
    return {**row, **totals(row, distance, decision.required(distance, PLAN["target"]))}
