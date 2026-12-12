"""Heisenberg propagation through a fixed tree of adjacent spin rotations."""

from functools import lru_cache

import numpy as np

from ..active.response import coefficient, propagation
from ..resources import modes
from ..resources.circuit import compile_mode
from ..resources.plans import sign_contrast


def paths(layers, output, width):
    """Gate sets along the unique routes from the leaves to the output."""
    routes = [None] * width
    routes[output] = 0
    gate = 1
    for layer in reversed(layers):
        for index, _ in layer:
            old = index + int(index < output)
            new = 2 * index + 1 - old
            if routes[old] is None or routes[new] is not None:
                raise ArithmeticError("Not an inward tree")
            routes[old] = routes[new] = routes[old] | gate
            gate <<= 1
    return routes


@lru_cache(maxsize=32)
def tree(size, time, start, width):
    receiver = modes.local(propagation(size, time), start, width)
    mode = receiver["mode"]
    layers, output = compile_mode(mode)
    routes = paths(layers, output, width)
    union = np.array([[(i | j).bit_count() for j in routes] for i in routes])
    different = np.array([[(i ^ j).bit_count() for j in routes] for i in routes])
    return np.outer(mode, mode.conj()), dict(depolarize=union, dephase=different)


def string_factor(plan, channel, error):
    if plan["family"] == "bare":
        return 1.
    exponent = 2 if channel == "dephase" else 4 + plan["width"] - plan["bits"]
    return (1 - error)**exponent


def response(plan, channel, error):
    if channel not in ("dephase", "depolarize") or not 0 <= error <= 1:
        raise ValueError("Invalid local channel")
    size, start, width = plan["size"], plan["start"], plan["width"]
    sign = 1 if plan["on_one"] == "A" else -1
    scale = sign * (1 - 2 * plan["p"])**plan["bits"]
    if plan["family"] in ("site", "mode"):
        projector, exponents = tree(size, plan["time"], start, width)
        matrix = projector * (1 - error)**exponents[channel]
        alpha = coefficient(plan["angle"])
        return lambda t: occupation(modes.section(propagation(size, t), start, width), matrix, scale * alpha)
    family = "pair" if plan["family"] == "grouped" else plan["family"]
    factor = scale * string_factor(plan, channel, error)
    return lambda t: factor * sign_contrast(modes.section(propagation(size, t), start, width), family)


def occupation(waves, matrix, weight):
    u, v = waves
    return float(2 * (weight * np.einsum("i,ij,j->", v.conj(), matrix, u)).real)
