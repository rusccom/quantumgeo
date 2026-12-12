"""Numerical cross-checks of the fixed experiment and complex signal transport."""

import numpy as np

from ..active.response import coefficient, propagation
from ..dephasing import propagate, reference
from ..robustness.channel import occupation
from . import balance, program, search


def slope(angles, args):
    rng = np.random.default_rng([program.PLAN["seed"], len(angles)])
    direction = rng.standard_normal(len(angles))
    step = 1e-5
    x = angles + .09 * direction
    direction /= np.linalg.norm(direction)
    right, left = (search.objective(x + s * step * direction, *args)[0] for s in (1, -1))
    derivative = search.objective(x, *args)[1] @ direction
    return float(abs((right - left) / (2 * step) - derivative) / max(1, abs(derivative)))


def measurement(width, error, edges, angles, score):
    matrices = program.rotations(angles)
    layers = program.layers(edges, matrices)
    effect = propagate.evolve(width, width // 2, layers, error)
    stats = propagate.inspect(effect)
    probe = np.ones(width)
    result = balance.evolve(edges, matrices, 1 - error, probe)
    details = balance.diagnostics(result, probe, error)
    independent = max(abs(stats["gain"] - score), abs(details["gain"] - score),
                      float(np.max(abs(effect - result[0]))))
    if independent > 1e-8 or details["gain"] > stats["mass"] + 1e-9:
        raise ArithmeticError("Inconsistent response")
    return dict(**details, mass=stats["mass"], cross_error=independent)


def complex_case(width, error):
    edges, angles = program.nested(width)
    rng = np.random.default_rng([program.PLAN["seed"], width])
    phase = np.exp(2j*np.pi*rng.random((len(edges), 2)))
    matrices = program.rotations(rng.normal(size=len(angles))) * phase[:, None]
    probe = np.exp(2j*np.pi*rng.random(width))
    result = balance.evolve(edges, matrices, 1 - error, probe)
    stats = balance.diagnostics(result, probe, error)
    layers = program.layers(edges, matrices)
    exact = reference.dense(width, width // 2, layers, error)
    return max(stats["balance_error"], float(np.max(abs(exact - result[0]))))


def spin_case(error):
    edges, angles = program.nested(4)
    angles = np.random.default_rng(program.PLAN["seed"]).normal(size=len(edges))
    layers = program.layers(edges, program.rotations(angles))
    effect = propagate.evolve(4, 2, layers, error)
    waves = [u[1:5] for u in propagation(12, 1.96)]
    predicted = occupation(waves, effect, coefficient(np.pi / 2))
    return abs(predicted - reference.spin(4, 2, layers, error))


def small():
    noise = program.PLAN["noise"]
    spin = max(spin_case(e) for e in noise)
    dense = max(complex_case(b, e) for b in (4, 8, 16) for e in noise)
    if max(dense, spin) > 1e-10:
        raise ArithmeticError("Independent dephasing checks failed")
    return dict(complex_cases=3 * len(noise), complex_error=dense, spin_cases=len(noise), spin_error=spin)
