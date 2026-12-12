"""Single-pair programs in reverse order. V acts on the measured projector."""

import json
from pathlib import Path

import numpy as np

from ..dephasing.checks import uniform_tree
from ..resources.circuit import compile_mode

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "protocol.json").read_text(encoding="utf-8"))


def rotations(angles):
    c, s = np.cos(angles), np.sin(angles)
    return np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)


def layers(edges, matrices):
    return [(np.array([j]), v.conj().T[None]) for j, v in zip(edges, matrices, strict=True)]


def tree(width, error):
    kernel = width * uniform_tree(width, 1 - error)
    values, modes = np.linalg.eigh(kernel)
    mode = abs(modes[:, -1])
    circuit, _ = compile_mode(mode)
    sequence = [(j, np.arctan2(u[0, 1].real, u[0, 0].real)) for layer in reversed(circuit) for j, u in layer]
    edges, angles = zip(*sequence, strict=True)
    stats = dict(uniform=float(kernel.sum() / width), optimum=float(values[-1]))
    return list(edges), np.array(angles), stats


def rounds(width, edges, angles):
    rng = np.random.default_rng([PLAN["seed"], width])
    sweeps = [rng.permutation(width - 1) for _ in range(width.bit_length() - 1)]
    prefix = np.concatenate(sweeps).tolist()
    return prefix + edges, np.concatenate((np.zeros(len(prefix)), angles))


def nested(width):
    edges = []
    for order in range(1, width.bit_length()):
        w = 2**order
        sweep = list(range((width - w) // 2, (width + w) // 2 - 1))
        for step in range(width // w):
            edges.extend(sweep[::-1] if step % 2 else sweep)
    return edges, np.zeros(len(edges))
