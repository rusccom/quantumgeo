"""Reproducible nearest-neighbor schedules, listed in Heisenberg order."""

import json
from pathlib import Path

import numpy as np

from ..resources.circuit import compile_mode

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "protocol.json").read_text(encoding="utf-8"))


def layer(left, angles):
    s, c = np.sin(angles), np.cos(angles)
    return np.asarray(left), np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)


def tree(width):
    program, _ = compile_mode(np.full(width, 1 / np.sqrt(width)))
    for group in reversed(program):
        left, matrices = zip(*group)
        yield np.array(left), np.array(matrices).real


def regular(width, rng):
    for k in range(2 * width):
        left = np.arange(k % 2, width - 1, 2)
        yield layer(left, rng.uniform(0, 2 * np.pi, len(left)))


def sweep(width, rng):
    center = width // 2
    for side in (range(center, width - 1), range(center - 1, -1, -1)):
        for edge in (list(side) + list(reversed(side))) * 2:
            yield layer([edge], rng.uniform(0, 2 * np.pi, 1))


def split(start, width):
    if width == 1:
        return
    half = width // 2
    mid = start + half
    yield layer([mid - 1], np.pi / 4)
    for edge in range(mid - 2, start + half // 2 - 1, -1):
        yield layer([edge], np.pi / 2)
    for edge in range(mid, mid + half // 2):
        yield layer([edge], -np.pi / 2)
    yield from split(start, half)
    yield from split(mid, half)


def program(name, width):
    if width < 4 or width & (width - 1):
        raise ValueError("The four schedules use powers of two starting at four")
    rng = np.random.default_rng([PLAN["seed"], width, list(PLAN["schedules"]).index(name)])
    choices = {"tree": tree(width), "regular": regular(width, rng),
               "sweep": sweep(width, rng), "split": split(0, width)}
    return list(choices[name])
