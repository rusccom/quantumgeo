"""Optimize actual contrast for a fixed tree and one additional contact."""

import numpy as np

from ..active import decision, front, response
from ..resources.circuit import compile_mode
from ..robustness.channel import paths
from . import channel
from .channel import PLAN


def signal(size, width):
    time, _ = front.preset(size//4)
    start = size//4 - width//2
    u, v = (wave[start:start+width] for wave in response.propagation(size, time))
    term = response.coefficient(np.pi/2) * np.outer(u, v.conj())
    return time, term + term.conj().T


def optimum(signal_matrix, error):
    width = len(signal_matrix)
    routes = paths(*compile_mode(np.ones(width)/np.sqrt(width)), width)
    kernel = np.array([[(1-error)**(i ^ j).bit_count() for i in routes] for j in routes])
    values, vectors = np.linalg.eigh(kernel * signal_matrix)
    index = np.argmax(abs(values))
    mode = vectors[:, index]
    phase = np.angle(mode * mode[np.argmax(abs(mode))].conj())
    phase[abs(mode) == 0] = 0
    layers, _ = compile_mode(abs(mode))
    sequence = [(j, np.arctan2(v[0, 1].real, v[0, 0].real)) for layer in reversed(layers) for j, v in layer]
    edges, angles = zip(*sequence, strict=True)
    return dict(bound=float(abs(values[index])), sign=int(np.sign(values[index])), phase=phase,
                edges=list(edges), angles=np.array(angles))


def target(matrix, phase, sign):
    z = np.exp(1j*phase)
    return sign * (z.conj()[:, None] * matrix * z).real


def budget(time, depth, contrast):
    distance = abs(contrast) * (1-2*PLAN["readout"])
    copies = decision.required(distance, PLAN["target"])
    success = float(decision.success(distance, copies))
    previous = float(decision.success(distance, copies-2)) if copies > 1 else .5
    if not previous < PLAN["target"] <= success:
        raise ArithmeticError("Copy threshold not bracketed")
    return dict(contrast=float(abs(contrast)), depth=depth, copies=copies, success=success,
                total=float(copies*(1+time+PLAN["tau"]*depth)))


def optimize(edges, start, objective, bits, noise):
    angles = channel.snap(start, bits)
    initial = float(np.sum(objective * channel.evolve(len(objective), edges, angles, noise)))
    for iteration in range(1, PLAN["passes"]+1):
        changed, score = channel.sweep(edges, angles, objective, bits, noise)
        if not changed:
            break
    matrix = channel.evolve(len(objective), edges, angles, noise)
    gap = abs(score - np.sum(objective * matrix))
    if gap > 1e-10 or score < initial-1e-10 or score <= 0 or abs(matrix.trace()-1) > 1e-10:
        raise ArithmeticError("Invalid discrete solution")
    return angles, dict(score=score, initial=initial, passes=iteration, stopped=changed == 0, gap=float(gap))


def evaluate(case, data, best, extra):
    time, matrix = data
    width, bits = case["width"], case["bits"]
    phase = channel.snap(best["phase"], bits)
    objective = target(matrix, phase, best["sign"])
    edges = [width//2]*extra + best["edges"]
    start = np.concatenate((np.zeros(extra), best["angles"]))
    noise = channel.settings(case["error"], case["jitter"])
    angles, stats = optimize(edges, start, objective, bits, noise)
    depth = (width+1)//2 + extra
    if not extra and stats["score"] > best["bound"] + 1e-10:
        raise ArithmeticError("The fixed tree exceeds its own spectral bound")
    program = dict(**case, extra=extra, sign=best["sign"], phase=phase.tolist(), angles=angles.tolist(), edges=edges)
    metrics = dict(**case, extra=extra, **stats, **budget(time, depth, stats["score"]))
    return metrics, program
